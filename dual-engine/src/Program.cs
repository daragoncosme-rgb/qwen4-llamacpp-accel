using System.Diagnostics;
using System.Text.RegularExpressions;
using MotorDual;

// Dual engine: named llama-server.exe, takes a llama-server command line and starts llama.cpp or Strata.
//   --engine llama|strata   (or the LLAMA_ENGINE variable). Default: llama.
var aj = Ajustes.Leer(); Reg.Es = aj.Language == "es";
var args0 = args.ToList();
var motor = Environment.GetEnvironmentVariable("LLAMA_ENGINE") ?? "llama";
for (int i = 0; i < args0.Count;)
{
    if (args0[i] == "--engine" && i + 1 < args0.Count) { motor = args0[i + 1]; args0.RemoveRange(i, 2); }
    else if (args0[i].StartsWith("--engine=")) { motor = args0[i][9..]; args0.RemoveAt(i); }
    else i++;
}
motor = motor.Trim().ToLowerInvariant();
Environment.SetEnvironmentVariable("LLAMA_ENGINE", null);
Console.OutputEncoding = new System.Text.UTF8Encoding(false);

if (!File.Exists(aj.LlamaExe)) { Reg.Motor(Reg.T($"falta el llama-server original: '{aj.LlamaExe}' (LlamaDir en motor-dual.json)", $"the original llama-server is missing: '{aj.LlamaExe}' (LlamaDir in motor-dual.json)")); if (motor != "strata") return 1; }
Procesos.AtarHijos();

// --help, --version and other queries: answered by the original
if (args0.Any(a => a is "-h" or "--help" or "--usage" or "--version" or "--list-devices" or "--license" or "-cl" or "--cache-list" || a.StartsWith("--completion-")))
{
    using var p = Procesos.Lanzar(Procesos.Info(aj.LlamaExe, args0), Reg.Linea, Reg.Error); p.WaitForExit(); return p.ExitCode;
}

using var fin = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; fin.Cancel(); };
AppDomain.CurrentDomain.ProcessExit += (_, _) => { try { fin.Cancel(); } catch { } };

var ops = OpcionesLlama.Leer(aj.LlamaExe);
if (motor == "strata")
{
    var (cod, motivo) = await ConStrata();
    if (motivo == null || fin.IsCancellationRequested) return cod;
    if (!aj.FallbackToLlama) { Reg.Motor(Reg.T("strata no arranca: ", "strata does not start: ") + motivo); return 1; }
    Reg.Motor("activo=llama motivo=" + motivo);
}
else Reg.Motor("activo=llama");
return ConLlama();

// ------------------------------------------------------------------ llama
int ConLlama()
{
    var a = Limpiar(args0);
    var malo = new Regex(@"(?:invalid argument|unknown argument|unrecognized (?:option|argument)|error while handling argument)[:\s]+[""']?(-{1,2}[A-Za-z0-9][\w-]*)", RegexOptions.IgnoreCase);
    string[] intocables = ["-m", "--model", "--port", "--host", "--api-key", "--api-key-file"];
    for (int intento = 0; ; intento++)
    {
        string? culpable = null;
        using var p = Procesos.Lanzar(Procesos.Info(aj.LlamaExe, a), l => { if (malo.Match(l) is { Success: true } m) culpable ??= m.Groups[1].Value; Reg.Linea(l); });
        try { p.WaitForExitAsync(fin.Token).Wait(); } catch { Procesos.Matar(p); return 0; }
        p.WaitForExit();
        if (p.ExitCode == 0 || culpable == null || intento >= 8 || intocables.Contains(culpable)) return p.ExitCode;
        int n = a.Count; a = Quitar(a, culpable); if (a.Count == n) return p.ExitCode;
        Reg.Motor(Reg.T($"llama-server no acepta {culpable}: se omite y se reintenta", $"llama-server does not accept {culpable}: dropped, trying again"));
    }
}

// drops what this llama-server does not know (according to its --help) before starting it
List<string> Limpiar(List<string> a)
{
    if (!ops.Leidas) return [.. a];
    var r = new List<string>(); bool saltar = false;
    foreach (var x in a)
    {
        // --strata-* are Strata's own options (ClusterControl passes them through): llama.cpp never gets them, without a warning
        if (x.StartsWith("--strata-", StringComparison.Ordinal)) { saltar = true; continue; }
        if (Argumentos.EsOpcion(x) && !ops.Admite(x) && !ops.Admite(x.Split('=')[0])) { saltar = true; Reg.Motor(Reg.T($"este llama-server no conoce {x}: se omite", $"this llama-server does not know {x}: skipped")); continue; }
        if (Argumentos.EsOpcion(x)) saltar = false; else if (saltar) continue;
        r.Add(x);
    }
    return r;
}
List<string> Quitar(List<string> a, string o)
{
    var r = new List<string>();
    for (int i = 0; i < a.Count; i++)
    {
        if (a[i] != o) { r.Add(a[i]); continue; }
        if (ops.LlevaValor(o) ?? (i + 1 < a.Count && !Argumentos.EsOpcion(a[i + 1]))) i++;
    }
    return r;
}

// ------------------------------------------------------------------ strata: null = ended normally; text = why it could not run (falls back to llama)
async Task<(int, string?)> ConStrata()
{
    var arg = new Argumentos(args0, ops); var st = new Strata(aj, arg); Process? aux = null;
    try { st.Comprobar(); } catch (Exception e) { return (1, Corto(e)); }
    var clave = arg.Valor("--api-key"); if (arg.Valor("--api-key-file") is { } kf && File.Exists(kf)) clave = string.Join(',', new[] { clave }.Concat(File.ReadAllLines(kf)).Where(x => !string.IsNullOrWhiteSpace(x)));
    var pas = new Pasarela(arg, st, clave);
    var host = arg.Valor("--host") ?? "127.0.0.1"; var puerto = (int)arg.Entero("--port", 8080);
    try { await pas.Abrir(host, puerto); } catch (Exception e) { Reg.Motor(Reg.T($"no se pudo abrir el puerto {puerto}: {Corto(e)}", $"cannot open port {puerto}: {Corto(e)}")); return (1, null); }
    try
    {
        await Task.Run(() => st.Preparar(fin.Token));
        st.Arrancar();
        aux = Auxiliar(st, pas);
        using var http = new HttpClient(new SocketsHttpHandler { UseProxy = false }) { Timeout = TimeSpan.FromSeconds(4) };
        var sw = Stopwatch.StartNew();
        while (true)
        {
            fin.Token.ThrowIfCancellationRequested();
            if (st.Proceso!.HasExited) { st.Proceso.WaitForExit(); throw new NoPuede(Reg.T($"Strata se cerro al cargar (codigo {st.Proceso.ExitCode}) {st.UltimoError()}", $"Strata exited while loading (code {st.Proceso.ExitCode}) {st.UltimoError()}")); }
            try { if ((await http.GetStringAsync($"http://127.0.0.1:{st.Puerto}/health")).Contains("\"loaded\": true")) break; } catch { }
            if (sw.Elapsed > TimeSpan.FromMinutes(20)) throw new NoPuede(Reg.T("Strata no termino de cargar en 20 minutos", "Strata did not finish loading in 20 minutes"));
            await Task.Delay(500, fin.Token);
        }
        await Calentar(st);
        for (int i = 0; i < 60 && !pas.AuxListo && aux is { HasExited: false }; i++) await Task.Delay(500, fin.Token);
        pas.Lista = true;
        Reg.Motor(Reg.T($"cargado en {sw.Elapsed.TotalSeconds:0} s", $"loaded in {sw.Elapsed.TotalSeconds:0} s")); Reg.Motor("activo=strata");
        Reg.Linea($"main: server is listening on http://{host}:{puerto}"); Reg.Linea("srv  update_slots: all slots are idle");
        await st.Proceso.WaitForExitAsync(fin.Token);
        Reg.Motor(Reg.T($"Strata se ha cerrado (codigo {st.Proceso.ExitCode}) {st.UltimoError()}", $"Strata has exited (code {st.Proceso.ExitCode}) {st.UltimoError()}"));
        return (1, null);
    }
    catch (OperationCanceledException) { return (0, null); }
    catch (Exception e) { return (1, Corto(e)); }
    finally { Procesos.Matar(aux); Procesos.Matar(st.Proceso); await pas.Cerrar(); }
}

// one long prompt is read before reporting ready, so that the first real request does not pay for
// the kernels and buffers that are set up on first use
async Task Calentar(Strata st)
{
    try
    {
        var sw = Stopwatch.StartNew(); var r = new Random(7); var t = new System.Text.StringBuilder();
        string[] v = ["public", "static", "async", "Task", "string", "int", "var", "return", "await", "foreach", "if", "else", "new", "List", "Dictionary", "the", "value", "of", "server", "agente", "prompt", "memoria", "tarjeta", "lista", "error", "file", "path", "token", "cache", "model"];
        for (int i = 0; i < 4200; i++) t.Append(v[r.Next(v.Length)]).Append(i % 9 == 8 ? $"_{r.Next(9999)};\n" : " ");
        using var h = new HttpClient(new SocketsHttpHandler { UseProxy = false }) { Timeout = TimeSpan.FromSeconds(90) };
        using var m = new HttpRequestMessage(HttpMethod.Post, $"http://127.0.0.1:{st.Puerto}/v1/chat/completions")
        {
            Content = new StringContent(new System.Text.Json.Nodes.JsonObject
            {
                ["messages"] = new System.Text.Json.Nodes.JsonArray(new System.Text.Json.Nodes.JsonObject { ["role"] = "user", ["content"] = t.ToString() }),
                ["max_tokens"] = 24, ["temperature"] = 0, ["chat_template_kwargs"] = new System.Text.Json.Nodes.JsonObject { ["enable_thinking"] = false }
            }.ToJsonString(), System.Text.Encoding.UTF8, "application/json")
        };
        m.Headers.TryAddWithoutValidation("Authorization", "Bearer " + st.Clave);
        using var x = await h.SendAsync(m, fin.Token); await x.Content.ReadAsStringAsync(fin.Token);
        Reg.Motor(Reg.T($"calentado en {sw.Elapsed.TotalSeconds:0} s", $"warmed up in {sw.Elapsed.TotalSeconds:0} s"));
    }
    catch (Exception e) when (e is not OperationCanceledException || !fin.IsCancellationRequested) { Reg.Motor(Reg.T("aviso: sin calentar: ", "warning: not warmed up: ") + Corto(e)); }
}

// the original llama-server, idle: no GPU and a dummy model with only the tokenizer and the template. Answers /tokenize, /apply-template, /tools and the web UI
Process? Auxiliar(Strata st, Pasarela pas)
{
    try
    {
        // a copy with another name, so that nobody takes it for a stray llama-server. The DLLs come from its folder (PATH)
        var exe = Path.Combine(AppContext.BaseDirectory, "llama-aux.exe"); var o = new FileInfo(aj.LlamaExe); var d = new FileInfo(exe);
        if (!d.Exists || d.Length != o.Length || d.LastWriteTimeUtc != o.LastWriteTimeUtc) try { File.Copy(o.FullName, exe, true); File.SetLastWriteTimeUtc(exe, o.LastWriteTimeUtc); } catch when (d.Exists) { }
        pas.PuertoAux = Procesos.PuertoLibre(); pas.ClaveAux = Guid.NewGuid().ToString("N") + Guid.NewGuid().ToString("N");
        List<string> b = ["-m", st.ModeloAux(), "-c", "512", "-b", "64", "-ub", "64", "-np", "1", "-ngl", "0", "-t", "2", "--host", "127.0.0.1", "--port", pas.PuertoAux.ToString()];
        void Si(params string[] x) { if (ops.Admite(x[0])) b.AddRange(x); }
        Si("--device", "none"); Si("--no-warmup"); if (ops.Admite("--load-mode")) Si("--load-mode", "mmap"); Si("--no-repack"); Si("--fit", "off"); Si("--cache-ram", "0"); Si("--lazy-mode", "on"); Si("--jinja");
        // from the command line, only what changes the web UI, the tools or the template
        var extra = new List<string>(); bool si = false;
        foreach (var x in Limpiar(args0))
        {
            if (Argumentos.EsOpcion(x)) si = Regex.IsMatch(x, @"^--(no-)?(ui|webui|tools|chat-template|reasoning-format|path$|alias|media-path|mcp|props$|agent)") || x == "-a";
            if (si) extra.Add(x);
        }
        Process Va(IEnumerable<string> a)
        {
            var i = Procesos.Info(exe, a); i.Environment["PATH"] = aj.LlamaDir + ";" + Environment.GetEnvironmentVariable("PATH"); i.Environment["CUDA_VISIBLE_DEVICES"] = "-1"; i.Environment["GGML_VK_VISIBLE_DEVICES"] = ""; i.Environment["LLAMA_API_KEY"] = pas.ClaveAux;
            return Procesos.Lanzar(i, l => { if (l.Contains("error", StringComparison.OrdinalIgnoreCase)) Reg.Linea("[auxiliar] " + l); });
        }
        var p = Va(b.Concat(extra));
        _ = Task.Run(async () =>
        {
            using var h = new HttpClient(new SocketsHttpHandler { UseProxy = false }) { Timeout = TimeSpan.FromSeconds(3) };
            for (int i = 0; i < 400 && !p.HasExited; i++) { try { if ((await h.GetAsync($"http://127.0.0.1:{pas.PuertoAux}/health")).IsSuccessStatusCode) { pas.AuxListo = true; return; } } catch { } await Task.Delay(500); }
            Reg.Motor(Reg.T("aviso: el llama auxiliar no arranco; /tokenize, /apply-template, /tools y la web no estaran disponibles (el chat si)", "warning: the llama.cpp helper did not start; /tokenize, /apply-template, /tools and the web UI are not available (chat is)"));
        });
        return p;
    }
    catch (Exception e) { Reg.Motor(Reg.T("aviso: sin llama auxiliar: ", "warning: no llama.cpp helper: ") + Corto(e)); return null; }
}

static string Corto(Exception e) { while (e is AggregateException { InnerException: { } x }) e = x; return Regex.Replace(e.Message, @"\s+", " ").Trim(); }
