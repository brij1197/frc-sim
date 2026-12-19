#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <vector>

// Grid (periodic). render.py reads NX, NZ and NPOUT too: keep them in step.
static const int NX = 24, NY = 24, NZ = 48;
static const int NG = NX * NY * NZ;
static const double DX = 1.0; // = di
static inline int I(int i, int j, int k) { return (k * NY + j) * NX + i; }
static inline int wx(int i) { return (i + NX) % NX; }
static inline int wy(int j) { return (j + NY) % NY; }
static inline int wz(int k) { return (k + NZ) % NZ; }

// Parameters
static const double DT = 0.025; // particle step
static const int NSUB = 4;      // field substeps per particle step
static const double TEND = 30.0;
static const double TE = 0.5;      // electron temperature
static const double ETA = 0.02;    // resistivity (enables reconnection)
static const double NFLOOR = 0.15; // density floor in Ohm's law
static const double EMAX = 5.0;    // |E| clamp in Ohm's law
static const double VTH = 0.35;    // ion thermal speed
static const double VDRIFT = 0.8;  // plasmoid translation speed
static const double B0Z = 1.0;     // uniform axial field
static const double APLAS = -0.9;  // plasmoid A_phi amplitude (reverses field)
static const double PA = 5.0;      // plasmoid radius scale
static const double PB = 6.0;      // plasmoid length scale
static const double ZC1 = 13.0, ZC2 = 35.0;
static const double DBUMP = 1.5;                                   // density enhancement in plasmoids
static const double RAMP_T0 = 16.0, RAMP_T1 = 22.0, RAMP_DB = 1.0; // compression
static const long NP = 220000;
static const int OUTEVERY = 20;  // steps between frame dumps
static const int DIAGEVERY = 100; // steps between diagnostics lines
static const int NPOUT = 15000;  // particles written per frame

// Fields
static std::vector<double> Bx(NG), By(NG), Bz(NG), Ex(NG), Ey(NG), Ez(NG);
static std::vector<double> den(NG), Jix(NG), Jiy(NG), Jiz(NG);
static std::vector<double> t1v(NG), t2v(NG), t3v(NG), h1(NG), h2(NG), h3(NG);

// Particles
static std::vector<double> px(NP), py(NP), pz(NP), pvx(NP), pvy(NP), pvz(NP);
static double wpart = 1.0;

// Operators
static void curl(const std::vector<double> &Ax, const std::vector<double> &Ay,
                 const std::vector<double> &Az,
                 std::vector<double> &Cx, std::vector<double> &Cy, std::vector<double> &Cz)
{
    const double h = 1.0 / (2 * DX);
    for (int k = 0; k < NZ; k++)
        for (int j = 0; j < NY; j++)
            for (int i = 0; i < NX; i++)
            {
                int ip = I(wx(i + 1), j, k), im = I(wx(i - 1), j, k);
                int jp = I(i, wy(j + 1), k), jm = I(i, wy(j - 1), k);
                int kp = I(i, j, wz(k + 1)), km = I(i, j, wz(k - 1));
                int c = I(i, j, k);
                Cx[c] = h * ((Az[jp] - Az[jm]) - (Ay[kp] - Ay[km]));
                Cy[c] = h * ((Ax[kp] - Ax[km]) - (Az[ip] - Az[im]));
                Cz[c] = h * ((Ay[ip] - Ay[im]) - (Ax[jp] - Ax[jm]));
            }
}

// Binomial 1-2-1 filter in each dimension.
static void smooth1(std::vector<double> &f)
{
    static std::vector<double> g(NG);
    for (int k = 0; k < NZ; k++)
        for (int j = 0; j < NY; j++)
            for (int i = 0; i < NX; i++)
                g[I(i, j, k)] = 0.25 * f[I(wx(i - 1), j, k)] + 0.5 * f[I(i, j, k)] + 0.25 * f[I(wx(i + 1), j, k)];
    for (int k = 0; k < NZ; k++)
        for (int j = 0; j < NY; j++)
            for (int i = 0; i < NX; i++)
                f[I(i, j, k)] = 0.25 * g[I(i, wy(j - 1), k)] + 0.5 * g[I(i, j, k)] + 0.25 * g[I(i, wy(j + 1), k)];
    for (int k = 0; k < NZ; k++)
        for (int j = 0; j < NY; j++)
            for (int i = 0; i < NX; i++)
                g[I(i, j, k)] = 0.25 * f[I(i, j, wz(k - 1))] + 0.5 * f[I(i, j, k)] + 0.25 * f[I(i, j, wz(k + 1))];
    f.swap(g);
}

// Ohm's law: E from B, with the ion moments den, Ji frozen.
static void ohm(const std::vector<double> &bx, const std::vector<double> &by,
                const std::vector<double> &bz)
{
    curl(bx, by, bz, t1v, t2v, t3v); // t*v = J = curl B
    const double h = 1.0 / (2 * DX);
    for (int k = 0; k < NZ; k++)
        for (int j = 0; j < NY; j++)
            for (int i = 0; i < NX; i++)
            {
                int c = I(i, j, k);
                double n = den[c] > NFLOOR ? den[c] : NFLOOR;
                double uex = (Jix[c] - t1v[c]) / n, uey = (Jiy[c] - t2v[c]) / n, uez = (Jiz[c] - t3v[c]) / n;
                double gnx = h * (den[I(wx(i + 1), j, k)] - den[I(wx(i - 1), j, k)]);
                double gny = h * (den[I(i, wy(j + 1), k)] - den[I(i, wy(j - 1), k)]);
                double gnz = h * (den[I(i, j, wz(k + 1))] - den[I(i, j, wz(k - 1))]);
                Ex[c] = std::clamp(-(uey * bz[c] - uez * by[c]) - TE * gnx / n + ETA * t1v[c], -EMAX, EMAX);
                Ey[c] = std::clamp(-(uez * bx[c] - uex * bz[c]) - TE * gny / n + ETA * t2v[c], -EMAX, EMAX);
                Ez[c] = std::clamp(-(uex * by[c] - uey * bx[c]) - TE * gnz / n + ETA * t3v[c], -EMAX, EMAX);
            }
    // damp grid-scale whistlers
    smooth1(Ex);
    smooth1(Ey);
    smooth1(Ez);
}

// Advance B by dt with midpoint RK2 (Faraday: dB/dt = -curl E), moments frozen.
static void advanceB(double dt)
{
    ohm(Bx, By, Bz);
    curl(Ex, Ey, Ez, t1v, t2v, t3v);
    for (int c = 0; c < NG; c++)
    {
        h1[c] = Bx[c] - 0.5 * dt * t1v[c];
        h2[c] = By[c] - 0.5 * dt * t2v[c];
        h3[c] = Bz[c] - 0.5 * dt * t3v[c];
    }
    ohm(h1, h2, h3);
    curl(Ex, Ey, Ez, t1v, t2v, t3v);
    for (int c = 0; c < NG; c++)
    {
        Bx[c] -= dt * t1v[c];
        By[c] -= dt * t2v[c];
        Bz[c] -= dt * t3v[c];
    }
}

// Particle <-> grid, cloud-in-cell on cell-centred nodes.
struct Stencil
{
    int i0, j0, k0;
    double fx, fy, fz;
};

static inline Stencil stencil(double x, double y, double z)
{
    double gx = x / DX - 0.5, gy = y / DX - 0.5, gz = z / DX - 0.5;
    int i0 = (int)floor(gx), j0 = (int)floor(gy), k0 = (int)floor(gz);
    return {i0, j0, k0, gx - i0, gy - j0, gz - k0};
}

static inline void gather(double x, double y, double z,
                          double &ex, double &ey, double &ez, double &bx, double &by, double &bz)
{
    Stencil s = stencil(x, y, z);
    ex = ey = ez = bx = by = bz = 0;
    for (int dk = 0; dk < 2; dk++)
        for (int dj = 0; dj < 2; dj++)
            for (int di = 0; di < 2; di++)
            {
                double w = (di ? s.fx : 1 - s.fx) * (dj ? s.fy : 1 - s.fy) * (dk ? s.fz : 1 - s.fz);
                int c = I(wx(s.i0 + di), wy(s.j0 + dj), wz(s.k0 + dk));
                ex += w * Ex[c];
                ey += w * Ey[c];
                ez += w * Ez[c];
                bx += w * Bx[c];
                by += w * By[c];
                bz += w * Bz[c];
            }
}

static void deposit()
{
    std::fill(den.begin(), den.end(), 0.0);
    std::fill(Jix.begin(), Jix.end(), 0.0);
    std::fill(Jiy.begin(), Jiy.end(), 0.0);
    std::fill(Jiz.begin(), Jiz.end(), 0.0);
    for (long p = 0; p < NP; p++)
    {
        Stencil s = stencil(px[p], py[p], pz[p]);
        for (int dk = 0; dk < 2; dk++)
            for (int dj = 0; dj < 2; dj++)
                for (int di = 0; di < 2; di++)
                {
                    double w = wpart * (di ? s.fx : 1 - s.fx) * (dj ? s.fy : 1 - s.fy) * (dk ? s.fz : 1 - s.fz);
                    int c = I(wx(s.i0 + di), wy(s.j0 + dj), wz(s.k0 + dk));
                    den[c] += w;
                    Jix[c] += w * pvx[p];
                    Jiy[c] += w * pvy[p];
                    Jiz[c] += w * pvz[p];
                }
    }
    smooth1(den);
    smooth1(Jix);
    smooth1(Jiy);
    smooth1(Jiz);
}

static inline void wrap(double &x, double length)
{
    if (x < 0)
        x += length;
    else if (x >= length)
        x -= length;
}

// Boris push, then move and wrap.
static void push(double dt)
{
    for (long p = 0; p < NP; p++)
    {
        double ex, ey, ez, bx, by, bz;
        gather(px[p], py[p], pz[p], ex, ey, ez, bx, by, bz);
        double vmx = pvx[p] + 0.5 * dt * ex, vmy = pvy[p] + 0.5 * dt * ey, vmz = pvz[p] + 0.5 * dt * ez;
        double tx = 0.5 * dt * bx, ty = 0.5 * dt * by, tz = 0.5 * dt * bz;
        double t2 = tx * tx + ty * ty + tz * tz;
        double sx = 2 * tx / (1 + t2), sy = 2 * ty / (1 + t2), sz = 2 * tz / (1 + t2);
        double wxv = vmx + (vmy * tz - vmz * ty), wyv = vmy + (vmz * tx - vmx * tz), wzv = vmz + (vmx * ty - vmy * tx);
        double vpx = vmx + (wyv * sz - wzv * sy), vpy = vmy + (wzv * sx - wxv * sz), vpz = vmz + (wxv * sy - wyv * sx);
        pvx[p] = vpx + 0.5 * dt * ex;
        pvy[p] = vpy + 0.5 * dt * ey;
        pvz[p] = vpz + 0.5 * dt * ez;
        px[p] += pvx[p] * dt;
        py[p] += pvy[p] * dt;
        pz[p] += pvz[p] * dt;
        wrap(px[p], NX * DX);
        wrap(py[p], NY * DX);
        wrap(pz[p], NZ * DX);
    }
}

// Initial condition
static double envl(double x, double y, double z, double zc)
{
    double rx = x - NX * DX / 2, ry = y - NY * DX / 2, dz = z - zc;
    double r2 = rx * rx + ry * ry;
    return exp(-r2 / (PA * PA) - dz * dz / (PB * PB));
}

static double nAnalytic(double x, double y, double z)
{
    return 1.0 + DBUMP * (envl(x, y, z, ZC1) + envl(x, y, z, ZC2));
}

static void init()
{
    // B from the vector potential of two flux rings, through the same discrete curl
    std::vector<double> Ax(NG, 0), Ay(NG, 0), Az(NG, 0);
    for (int k = 0; k < NZ; k++)
        for (int j = 0; j < NY; j++)
            for (int i = 0; i < NX; i++)
            {
                double x = (i + 0.5) * DX, y = (j + 0.5) * DX, z = (k + 0.5) * DX;
                double rx = x - NX * DX / 2, ry = y - NY * DX / 2;
                double r = sqrt(rx * rx + ry * ry) + 1e-12;
                double aphi = APLAS * r * (envl(x, y, z, ZC1) + envl(x, y, z, ZC2));
                Ax[I(i, j, k)] = -aphi * ry / r;
                Ay[I(i, j, k)] = aphi * rx / r;
            }
    curl(Ax, Ay, Az, Bx, By, Bz);
    for (int c = 0; c < NG; c++)
        Bz[c] += B0Z;

    // Particles: rejection-sample the density, drifting Maxwellian
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> U(0, 1);
    std::normal_distribution<double> G(0, VTH);
    double nmax = 1.0 + DBUMP;
    double nint = 0;
    for (int k = 0; k < NZ; k++)
        for (int j = 0; j < NY; j++)
            for (int i = 0; i < NX; i++)
                nint += nAnalytic((i + 0.5) * DX, (j + 0.5) * DX, (k + 0.5) * DX) * DX * DX * DX;
    wpart = nint / NP / (DX * DX * DX);
    for (long p = 0; p < NP; p++)
    {
        double x, y, z;
        do
        {
            x = U(rng) * NX * DX;
            y = U(rng) * NY * DX;
            z = U(rng) * NZ * DX;
        } while (U(rng) * nmax > nAnalytic(x, y, z));
        px[p] = x;
        py[p] = y;
        pz[p] = z;
        pvx[p] = G(rng);
        pvy[p] = G(rng);
        pvz[p] = G(rng) + VDRIFT * envl(x, y, z, ZC1) - VDRIFT * envl(x, y, z, ZC2); // toward each other
    }
}

// Output: t, then den, Bz, Bx on the y midplane, then NPOUT particles as (x, y, z, |v|), all float32.
static bool dumpFrame(int fr, double t)
{
    char fn[128];
    snprintf(fn, sizeof fn, "out/frame_%04d.bin", fr);
    FILE *f = fopen(fn, "wb");
    if (!f)
    {
        perror(fn);
        return false;
    }
    float tt = (float)t;
    fwrite(&tt, 4, 1, f);
    const int jmid = NY / 2;
    auto wslice = [&](const std::vector<double> &F)
    {
        for (int k = 0; k < NZ; k++)
            for (int i = 0; i < NX; i++)
            {
                float v = (float)F[I(i, jmid, k)];
                fwrite(&v, 4, 1, f);
            }
    };
    wslice(den);
    wslice(Bz);
    wslice(Bx);
    for (int p = 0; p < NPOUT; p++)
    {
        float o[4] = {(float)px[p], (float)py[p], (float)pz[p],
                      (float)sqrt(pvx[p] * pvx[p] + pvy[p] * pvy[p] + pvz[p] * pvz[p])};
        fwrite(o, 4, 4, f);
    }
    fclose(f);
    return true;
}

// Prints one diagnostics line; returns false if the energies are no longer finite.
static bool diagnostics(double t)
{
    double ke = 0, me = 0, bmax = 0, nmin = 1e9, nmax = 0;
    for (long p = 0; p < NP; p++)
        ke += 0.5 * wpart * (pvx[p] * pvx[p] + pvy[p] * pvy[p] + pvz[p] * pvz[p]);
    for (int c = 0; c < NG; c++)
    {
        double b2 = Bx[c] * Bx[c] + By[c] * By[c] + Bz[c] * Bz[c];
        me += 0.5 * b2;
        bmax = std::max(bmax, sqrt(b2));
        nmin = std::min(nmin, den[c]);
        nmax = std::max(nmax, den[c]);
    }
    printf("t=%6.2f  KE=%9.2f  ME=%9.2f  Bmax=%5.2f  n=[%4.2f,%4.2f]\n",
           t, ke, me, bmax, nmin, nmax);
    fflush(stdout);
    return std::isfinite(ke) && std::isfinite(me);
}

int main()
{
    std::filesystem::create_directories("out");
    init();
    deposit();
    const int nsteps = (int)(TEND / DT);
    int fr = 0;
    auto wall0 = std::chrono::steady_clock::now();
    for (int s = 0; s <= nsteps; s++)
    {
        double t = s * DT;
        if (s % OUTEVERY == 0 && !dumpFrame(fr++, t))
            return 1;
        if (s % DIAGEVERY == 0 && !diagnostics(t))
        {
            printf("BLOWUP\n");
            return 1;
        }
        deposit();
        for (int ss = 0; ss < NSUB; ss++)
            advanceB(DT / NSUB);
        // External compression: ramp a uniform Bz (div-free, valid with periodic boundaries)
        if (t > RAMP_T0 && t < RAMP_T1)
            for (int c = 0; c < NG; c++)
                Bz[c] += RAMP_DB / (RAMP_T1 - RAMP_T0) * DT;
        ohm(Bx, By, Bz); // fresh E for the push
        push(DT);
    }
    auto wall1 = std::chrono::steady_clock::now();
    printf("done: %d steps, %ld particles, %.1f s\n", nsteps, NP,
           std::chrono::duration<double>(wall1 - wall0).count());
    return 0;
}
