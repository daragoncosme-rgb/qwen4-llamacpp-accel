using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace MotorDual;

/// <summary>Child processes. All of them are in a Windows job object: if the dual engine dies (killed included), they die too and free the GPU.</summary>
public static class Procesos
{
    [DllImport("kernel32", SetLastError = true, CharSet = CharSet.Unicode)] private static extern nint CreateJobObject(nint a, string? n);
    [DllImport("kernel32", SetLastError = true)] private static extern bool SetInformationJobObject(nint j, int c, nint i, int l);
    [DllImport("kernel32", SetLastError = true)] private static extern bool AssignProcessToJobObject(nint j, nint p);
    [DllImport("kernel32")] private static extern nint GetCurrentProcess();

    [StructLayout(LayoutKind.Sequential)]
    private struct Basic { public long A, B; public uint Flags; public nuint Min, Max; public uint Act; public nuint Aff; public uint Pri, Sch; }
    [StructLayout(LayoutKind.Sequential)]
    private struct Ext { public Basic B; public ulong R1, R2, R3, R4, R5, R6; public nuint P1, P2, P3, P4; }

    private static nint _job;

    /// <summary>Puts this process in the job: whatever it starts later (and its children) inherits the membership.</summary>
    public static void AtarHijos()
    {
        if (!OperatingSystem.IsWindows()) return;
        _job = CreateJobObject(0, null);
        var e = new Ext(); e.B.Flags = 0x2000;                          // KILL_ON_JOB_CLOSE
        int n = Marshal.SizeOf<Ext>(); var p = Marshal.AllocHGlobal(n);
        try { Marshal.StructureToPtr(e, p, false); SetInformationJobObject(_job, 9, p, n); } finally { Marshal.FreeHGlobal(p); }
        if (!AssignProcessToJobObject(_job, GetCurrentProcess())) Reg.Motor(Reg.T("aviso: no se pudieron atar los procesos hijos (codigo ", "warning: the child processes could not be tied to this one (code ") + Marshal.GetLastWin32Error() + ")");
    }

    public static ProcessStartInfo Info(string exe, IEnumerable<string> args, bool redirigir = true)
    {
        var i = new ProcessStartInfo(exe) { UseShellExecute = false, CreateNoWindow = true };
        if (redirigir) { i.RedirectStandardOutput = i.RedirectStandardError = true; i.StandardOutputEncoding = i.StandardErrorEncoding = Encoding.UTF8; }
        foreach (var a in args) i.ArgumentList.Add(a);
        return i;
    }

    public static Process Lanzar(ProcessStartInfo i, Action<string> linea, Action<string>? error = null)
    {
        var p = new Process { StartInfo = i, EnableRaisingEvents = true };
        p.OutputDataReceived += (_, e) => { if (e.Data != null) linea(e.Data); };
        p.ErrorDataReceived += (_, e) => { if (e.Data != null) (error ?? linea)(e.Data); };
        p.Start(); p.BeginOutputReadLine(); p.BeginErrorReadLine();
        return p;
    }

    public static (int codigo, string texto) Ejecutar(string exe, IEnumerable<string> args, int ms, string? cwd = null, Action<string>? linea = null, Dictionary<string, string>? env = null)
    {
        var sb = new StringBuilder(); var i = Info(exe, args);
        if (cwd != null) i.WorkingDirectory = cwd;
        if (env != null) foreach (var (k, v) in env) i.Environment[k] = v;
        using var p = Lanzar(i, l => { lock (sb) sb.AppendLine(l); linea?.Invoke(l); });
        if (!p.WaitForExit(ms)) { Matar(p); return (-1, sb.ToString()); }
        p.WaitForExit();
        lock (sb) return (p.ExitCode, sb.ToString());
    }

    public static void Matar(Process? p) { try { if (p is { HasExited: false }) { p.Kill(true); p.WaitForExit(8000); } } catch { } }

    public static int PuertoLibre()
    {
        using var s = new System.Net.Sockets.TcpListener(System.Net.IPAddress.Loopback, 0);
        s.Start(); return ((System.Net.IPEndPoint)s.LocalEndpoint).Port;
    }
}
