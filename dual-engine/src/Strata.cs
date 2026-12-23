using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace MotorDual;

public sealed class NoPuede(string m) : Exception(m);

/// <summary>Translates the llama-server configuration to Strata, prepares the model the first time and starts the Strata server.</summary>
public sealed class Strata(Ajustes aj, Argumentos arg)
{
    public string Modelo { get; private set; } = "";
    public string Alias { get; private set; } = "";
    public long CtxPorSlot { get; private set; }
    public int Slots { get; private set; } = 1;
    public bool Imagenes { get; private set; }
    public int Puerto { get; private set; }
    public string Clave { get; } = Guid.NewGuid().ToString("N") + Guid.NewGuid().ToString("N");
    public Process? Proceso { get; private set; }
    private string _ple = "", _dir = "", _registro = "";

    // ------------------------------------------------------------ check
    public void Comprobar()
    {
        foreach (var f in new[] { aj.Python, Path.Combine(aj.StrataControl, "serve", "server.py") })
            if (!File.Exists(f)) throw new NoPuede(Reg.T("falta ", "missing: ") + f);
        Modelo = arg.Valor("--model") ?? throw new NoPuede(Reg.T("no se indico el modelo (-m)", "no model given (-m)"));
        if (!File.Exists(Modelo)) throw new NoPuede(Reg.T("no existe el modelo ", "the model does not exist: ") + Modelo);
        Dictionary<string, object> g;
        try { g = Gguf.Leer(Modelo); } catch (Exception e) { throw new NoPuede(Reg.T("no se pudo leer el GGUF: ", "cannot read the GGUF: ") + e.Message); }
        long N(string k) => g.TryGetValue("qwen4exp." + k, out var v) && v is long n ? n : 0;
        var arq = g.GetValueOrDefault("general.architecture") as string ?? "?";
        bool qwen4 = arq == "qwen4exp" && N("embedding_length") == 2048 && N("expert_count") == 256;
        // any other model Strata runs: the run config Strata itself wrote for it (strata launch --model-path), given with --strata-config or found beside Strata
        var rc = V("--strata-config") is { } rc0 && File.Exists(rc0) ? rc0 : null;
        if (rc == null && !qwen4) rc = ConfigDeStrata(Modelo);
        if (rc != null && (!qwen4 || V("--strata-config") != null))
        {
            try { _generico = JsonNode.Parse(File.ReadAllText(rc)) as JsonObject; } catch (Exception e) { throw new NoPuede(Reg.T($"no se pudo leer la configuracion de Strata {rc}: {e.Message}", $"cannot read Strata's run config {rc}: {e.Message}")); }
            if (_generico == null || _generico["args"] is not JsonArray) throw new NoPuede(Reg.T($"{rc} no es una configuracion de Strata", $"{rc} is not a Strata run config"));
            _rc = rc;
        }
        else if (!qwen4)
            throw new NoPuede(Reg.T($"este modelo ({arq}) no es Qwen4-35B-A3B y Strata no tiene configuracion para el (creala en ClusterControl: Sistema > Motores de Strata)",
                                    $"this model ({arq}) is not Qwen4-35B-A3B and Strata has no run config for it (make one with `strata launch --model-path`)"));
        if (_generico == null && !File.Exists(aj.StrataExe)) throw new NoPuede(Reg.T("falta ", "missing: ") + aj.StrataExe);
        var m = Regex.Match(Modelo, @"-00001-of-(\d{5})\.gguf$", RegexOptions.IgnoreCase);
        _ple = m.Success ? Modelo[..m.Index] + $"-00002-of-{m.Groups[1].Value}.gguf" : "";
        if (_generico == null && !File.Exists(_ple)) throw new NoPuede(Reg.T("falta la segunda parte del modelo (la tabla PLE)", "the second part of the model (the PLE table) is missing"));
        Alias = (arg.Valor("--alias") ?? Path.GetFileName(Modelo)).Split(',')[0];
        // what changes the model or the kind of server and Strata cannot do: llama.cpp answers instead (a start without it would give other answers)
        foreach (var (ops, que) in new (string[], string)[]
        {
            (["--lora", "--lora-scaled"], "LoRA"), (["--embedding", "--embeddings"], "embeddings"), (["--rerank", "--reranking"], "reranking"),
            (["--pooling"], "pooling"), (["--override-kv"], "--override-kv"), (["--grammar", "--grammar-file"], Reg.T("gramatica GBNF", "a GBNF grammar")),
        })
            if (arg.Lista.Any(x => ops.Contains(x.Opcion)))
                throw new NoPuede(Reg.T($"Strata no admite {que} ({ops[0]})", $"Strata does not do {que} ({ops[0]})"));

        if (_generico != null)
        {
            // the run config decides; what the command line says (-np, -c) wins over it
            Slots = arg.Lista.Any(x => x.Opcion is "-np" or "--parallel") ? (int)Math.Clamp(arg.Entero("--parallel", 1), 1, 64) : (int)(_generico["parallel"]?.GetValue<long>() ?? 1);
            var mc = Valor(_generico["args"]!.AsArray(), "--max-context");
            long c2 = arg.Entero("--ctx-size", 0);
            CtxPorSlot = c2 > 0 ? Math.Max(4096, c2 / Slots) : long.TryParse(mc, out var n2) ? n2 : 0;
            Imagenes = _generico["vision"] != null || _generico["args"]!.AsArray().Any(x => x?.ToString() == "--vision");
            _bloques = g.TryGetValue(arq + ".block_count", out var bc) && bc is long nb ? (int)nb : 0;
            Reg.Motor(Reg.T($"modelo {arq} con la configuracion de Strata {rc}", $"model {arq} with Strata's run config {rc}"));
            return;
        }
        Slots = (int)Math.Clamp(arg.Entero("--parallel", 1), 1, 8);
        long c = arg.Entero("--ctx-size", 0);
        if (c <= 0) c = Math.Min(65536L * Slots, 262144);
        CtxPorSlot = Math.Clamp(c / Slots, 4096, 1048576);             // llama.cpp splits -c among the slots; Strata takes it per slot
        if (arg.Entero("--kv-unified-per-slot", 0) is > 0 and var ps) CtxPorSlot = Math.Clamp(ps, 4096, 1048576);
    }

    // ------------------------------------------------------------ prepare (once per model)
    public void Preparar(CancellationToken ct)
    {
        if (_generico != null)       // Strata prepared it (its own setup); the helper's dummy model goes to registros
        {
            _dir = Path.Combine(AppContext.BaseDirectory, "registros", "aux-" + Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(Modelo)))[..12].ToLowerInvariant());
            Directory.CreateDirectory(_dir);
            return;
        }
        var fi = new FileInfo(Modelo);
        var nombre = Regex.Replace(Path.GetFileNameWithoutExtension(Modelo), @"-00001-of-\d+$", "") + "_" + (fi.Length / 1000 % 1000000).ToString("x") + fi.LastWriteTimeUtc.ToString("yyMMddHHmm");
        nombre = Regex.Replace(nombre, @"[^\w.-]", "_");
        foreach (var c in aj.Cache) if (File.Exists(Path.Combine(c, nombre, "listo.json"))) { _dir = Path.Combine(c, nombre); Reg.Motor(Reg.T("modelo ya preparado: ", "model already prepared: ") + _dir); return; }

        long hace = fi.Length + 3L * (1 << 30);
        var raiz = aj.Cache.FirstOrDefault(c => { try { return new DriveInfo(Path.GetPathRoot(Path.GetFullPath(c))!).AvailableFreeSpace > hace; } catch { return false; } })
            ?? throw new NoPuede(Reg.T($"hacen falta {hace >> 30} GB libres para preparar el modelo y no los hay en: {string.Join(", ", aj.Cache)}", $"{hace >> 30} GB of free space are needed to prepare the model and none of these has it: {string.Join(", ", aj.Cache)}"));
        var d = Path.Combine(raiz, nombre); var tmp = d + ".tmp";
        try { if (Directory.Exists(tmp)) Directory.Delete(tmp, true); } catch { }
        Directory.CreateDirectory(tmp);
        Reg.Motor(Reg.T($"preparando modelo... (solo la primera vez, unos {hace >> 30} GB en {raiz})", $"preparing model... (first time only, about {hace >> 30} GB in {raiz})"));
        var trunk = Path.Combine(tmp, "trunk40.gguf");
        try
        {
            Paso(Reg.T("1/4 separando capas", "1/4 splitting layers"), ["tools/qwen4_split_gguf.py", "--gguf", Modelo, "--out", trunk, "--iq1s-as-iq1m"], ct);
            Paso(Reg.T("2/4 empaquetando", "2/4 packing"), ["tools/iq_pack.py", "--gguf", trunk, "--out", Path.Combine(tmp, "pack"), "--compat-bf16"], ct);
            var mtp = Path.Combine(tmp, "mtp-rt");
            try
            {
                Paso(Reg.T("3/4 cabeza MTP", "3/4 MTP head"), ["tools/qwen4_mtp_rt.py", "--gguf", Modelo, "--out", mtp, "--experts", "native"], ct);
                File.Copy(Path.Combine(aj.StrataControl, "data", "draft_vocab.bin"), Path.Combine(mtp, "draft_vocab.bin"), true);
            }
            catch (NoPuede) { Reg.Motor(Reg.T("aviso: el modelo no trae cabeza MTP; se usara sin ella", "warning: the model has no MTP head; running without it")); try { Directory.Delete(mtp, true); } catch { } }
            Paso(Reg.T("4/4 perfil de expertos", "4/4 expert profile"), ["-c", "import sys; sys.path.insert(0, sys.argv[1]); from strata_control.qwen4_family import write_uniform_profile as w; w(sys.argv[2])",
                aj.StrataControl, Path.Combine(tmp, "profile.bin")], ct);
            File.WriteAllText(Path.Combine(tmp, "listo.json"), JsonSerializer.Serialize(new { modelo = Modelo, bytes = fi.Length, fecha = DateTime.Now }));
            Directory.Move(tmp, d);
        }
        catch { try { Directory.Delete(tmp, true); } catch { } throw; }
        _dir = d;
    }

    private void Paso(string que, string[] a, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        Reg.Motor(Reg.T("preparando modelo... ", "preparing model... ") + que);
        using var pulso = new Timer(_ => Reg.Motor(Reg.T("preparando modelo... ", "preparing model... ") + que), null, 20000, 20000);
        var (cod, txt) = Procesos.Ejecutar(aj.Python, a, 3600_000, aj.StrataControl, null, new() { ["PYTHONUTF8"] = "1" });
        if (cod != 0) throw new NoPuede(Reg.T($"fallo al preparar ({que}): ", $"preparation failed ({que}): ") + (txt.Split('\n').LastOrDefault(l => l.Trim().Length > 0)?.Trim() ?? "codigo " + cod));
    }

    /// <summary>The dummy model of the llama.cpp helper (made once, in less than a second).</summary>
    public string ModeloAux() { var f = Path.Combine(_dir, "auxiliar.gguf"); if (!File.Exists(f)) Gguf.Auxiliar(Modelo, f); return f; }

    // ------------------------------------------------------------ GPUs
    private sealed record Gpu(int Indice, string Uuid, string Nombre, int MiB);

    private static List<Gpu> Tarjetas()
    {
        var l = new List<Gpu>();
        try
        {
            var (_, t) = Procesos.Ejecutar("nvidia-smi", ["--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"], 10000);
            foreach (var x in t.Split('\n')) { var p = x.Split(',', StringSplitOptions.TrimEntries); if (p.Length == 4 && int.TryParse(p[0], out var i)) l.Add(new(i, p[1], p[2], int.Parse(p[3]))); }
        }
        catch { }
        // the ones that CUDA_VISIBLE_DEVICES leaves, in its order
        var ver = Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES");
        if (string.IsNullOrWhiteSpace(ver)) return l;
        return ver.Split(',', StringSplitOptions.TrimEntries).Select(v => l.FirstOrDefault(g => g.Uuid.StartsWith(v, StringComparison.OrdinalIgnoreCase) || g.Indice.ToString() == v)).OfType<Gpu>().ToList();
    }
    /// <summary>"CUDA1" -> that card of the visible ones (CUDA numbers them in CUDA_VISIBLE_DEVICES order); null for anything else.</summary>
    private static Gpu? Cuda(List<Gpu> l, string? d) => d != null && Regex.Match(d.Trim(), @"^CUDA(\d+)$", RegexOptions.IgnoreCase) is { Success: true } m && int.Parse(m.Groups[1].Value) < l.Count ? l[int.Parse(m.Groups[1].Value)] : null;

    /// <summary>The card Strata runs on, as llama.cpp would choose its main one: --device (the cards it may use), -ts (the ones with a share), -mg (the main one);
    /// without them the supported card with the most memory. Strata runs on one card: the others of -ts are said in the log.</summary>
    private Gpu? Elegir(List<Gpu> gpus)
    {
        var lista = gpus;
        if (V("-dev", "--device") is { } dv && !dv.Equals("none", StringComparison.OrdinalIgnoreCase))
        {
            var dd = dv.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).Select(x => Cuda(gpus, x)).ToList();
            if (dd.All(x => x != null)) lista = dd!;
        }
        var cand = lista;
        if (V("-ts", "--tensor-split") is { } ts)
        {
            var w = ts.Split(new[] { ',', '/' }, StringSplitOptions.TrimEntries).Select(x => double.TryParse(x, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var f) ? f : 0).ToList();
            var con = lista.Where((g, i) => i < w.Count && w[i] > 0).ToList();
            if (con.Count > 0) cand = con;
        }
        Gpu? g0 = null;
        if (V("-mg", "--main-gpu") is { } mg && int.TryParse(mg, out var im) && im >= 0 && im < lista.Count && Sirve(lista[im])) g0 = lista[im];
        g0 ??= cand.Where(Sirve).MaxBy(g => g.MiB) ?? gpus.Where(Sirve).MaxBy(g => g.MiB);
        var resto = cand.Where(g => g != g0 && Sirve(g)).Select(g => g.Nombre).ToList();
        if (resto.Count > 0) Reg.Motor(Reg.T($"Strata usa una sola tarjeta ({g0?.Nombre}); no reparte capas en {string.Join(", ", resto)}",
                                             $"Strata runs on one card ({g0?.Nombre}); it does not split layers onto {string.Join(", ", resto)}"));
        _gpus = gpus;
        return g0;
    }
    private List<Gpu> _gpus = [];

    // this Strata package needs Turing or newer; no Pascal/Maxwell
    private static bool Sirve(Gpu g) => !Regex.IsMatch(g.Nombre, @"GTX (9|10)\d\d|GT \d|\bP\d{3,4}\b|TITAN X", RegexOptions.IgnoreCase);

    // ------------------------------------------------------------ start
    public void Arrancar()
    {
        if (_generico != null) { ArrancarGenerico(); return; }
        var gpus = Tarjetas();
        var gpu = Elegir(gpus) ?? throw new NoPuede(Reg.T("no hay una NVIDIA compatible con Strata", "no NVIDIA GPU that Strata supports"));
        if (gpu.MiB < 6000) throw new NoPuede(Reg.T($"la {gpu.Nombre} tiene poca memoria para Strata", $"the {gpu.Nombre} has too little memory for Strata"));
        string P(string f) => Path.Combine(_dir, f);
        // speculation: what --spec-type asks for, else the measured default (MTP with one agent, a short window with several)
        var tipo = (V("--spec-type") ?? "").ToLowerInvariant();
        bool ninguna = tipo.Split(',').All(t => t.Trim() == "none") && tipo != "";
        bool pideMtp = tipo.Contains("draft-mtp"), pideNgram = tipo.Contains("ngram") && !pideMtp, pideDf = tipo.Contains("dflash");
        var md = V("-md", "--model-draft", "--spec-draft-model");
        // DFlash2: Strata's server builds its options itself from "drafting": "dflash2" and --draft-model (one drafter: no MTP layer). One request at a time.
        bool df = pideDf && md != null && (Directory.Exists(md) || File.Exists(md)) && Slots == 1;
        if (pideDf && !df) Reg.Motor(Slots > 1 ? Reg.T("--spec-type dflash: Strata solo lo hace con un agente (-np 1); se sigue con lo de siempre", "--spec-type dflash: Strata does it with one slot only (-np 1); going on with the default")
                                               : Reg.T("--spec-type dflash: Strata necesita -md con un paquete DFlash2 (tools/dflash2_pack.py); se sigue con lo de siempre",
                                                       "--spec-type dflash: Strata needs -md with a DFlash2 pack (tools/dflash2_pack.py); going on with the default"));
        if (tipo != "" && !ninguna && !pideMtp && !pideNgram && !pideDf)
            Reg.Motor(Reg.T($"--spec-type {tipo}: Strata no tiene ese borrador; se sigue con lo de siempre", $"--spec-type {tipo}: Strata has no such drafter; going on with the default"));
        bool mtp = Directory.Exists(P("mtp-rt")) && !ninguna && !pideNgram && !df && (pideMtp || Slots == 1);
        if (pideMtp && !Directory.Exists(P("mtp-rt"))) Reg.Motor(Reg.T("--spec-type draft-mtp: el modelo no trae cabeza MTP", "--spec-type draft-mtp: the model has no MTP head"));
        var kk = (arg.Valor("--cache-type-k") ?? "q8_0").ToLowerInvariant(); var kvv = (arg.Valor("--cache-type-v") ?? kk).ToLowerInvariant();
        bool F16(string t) => t is "f16" or "bf16" or "f32";
        var kv = F16(kk) ? "fp16" : kk == "q8_0" && kvv.StartsWith("q4") ? "k8v4" : kk.StartsWith("q4") ? "q4_0" : "int8";
        var a = new List<string>
        {
            "--pack", P("pack"), "--native", P("trunk40.gguf"), "--native-dense-gguf", P("trunk40.gguf"), "--ple-gguf", _ple, "--expert-profile", P("profile.bin"),
            "--expert-cache", "auto", "--prefill", "4096", "--vram-reserve-mib", "512", "--kv", kv, "--max-context", CtxPorSlot.ToString(),
        };
        // the part of the context that is seldom read goes to RAM: more room for experts on the GPU
        long residente = Slots == 1 ? 32768 : 16384;
        if (CtxPorSlot > residente * 3 / 2) a.AddRange(["--kv-resident", residente.ToString()]);
        a.AddRange(mtp ? ["--mtp", P("mtp-rt"), "--spec", "3", "--spec-min-p", "0.5"] : ["--spec", "2"]);
        if (mtp && Slots > 1) a.Add("--batch-mtp");
        if (df) { a.AddRange(["--draft-model", md!]); if (File.Exists(P(Path.Combine("mtp-rt", "draft_vocab.bin")))) a.AddRange(["--mtp-draft-vocab", P(Path.Combine("mtp-rt", "draft_vocab.bin"))]); }
        if (ninguna) a.AddRange(["--suffix-draft", "0", "--lookup-max-t", "0"]);
        for (int i = 0; i < aj.StrataArgs.Length; i++) Poner(a, aj.StrataArgs, ref i);
        // what the command line (ClusterControl) sets wins over motor-dual.json and over the server's own adjustments
        var mias = Traducir(a, df);
        for (int i = 0; i < mias.Count; i++) Poner(a, [.. mias], ref i);
        if (_dos.Count > 0) { int j = a.IndexOf(_dos[0]); if (j >= 0) a.RemoveRange(j, Math.Min(3, a.Count - j)); a.AddRange(_dos); }

        var cfg = new JsonObject
        {
            ["exe"] = aj.StrataExe, ["arch"] = "qwen4exp_q4_lite", ["backend"] = "cuda", ["model_name"] = Alias, ["cwd"] = _dir, ["tokenizer"] = _tokenizer ?? P(Path.Combine("pack", "tokenizer")),
            ["drafting"] = df ? "dflash2" : mtp ? "mtp" : "off", ["open_browser"] = false,
            // our values win over the automatic adjustments of its server
            ["user_args"] = new JsonArray(new[] { "--vram-reserve-mib", a[a.IndexOf("--vram-reserve-mib") + 1] }.Concat(SinOpcion(mias, "--vram-reserve-mib")).Concat(_dos)
                                          .Select(x => (JsonNode)x!).ToArray()),
        };
        foreach (var (k, v) in _cfgCc) cfg[k] = v?.DeepClone();
        if (Slots > 1) cfg["parallel"] = Slots;
        // remembers which experts are really used: the next start begins with them on the GPU
        cfg["expert_profile_save"] = P("expertos-aprendidos.bin"); cfg["expert_profile_save_every"] = 3;

        var mm = arg.Valor("--mmproj"); string donde = "";
        if (mm != null && File.Exists(mm) && File.Exists(aj.VisionExe) && !arg.Lista.Any(x => x.Opcion == "--no-mmproj"))
        {
            // measured with a 1080p image: 0.5 s on an RTX 3060, 7.8 s on a GTX 1650 at 512 tokens (29 s at 1024), 17 s on the CPU at 1024.
            // One slot: on the main GPU, on demand; the server makes room in the expert cache and takes it back after 2 minutes without images.
            // Several slots: the cache cannot shrink while they run, so the reader stays on another GPU (or the CPU), at a smaller size
            var otra = Slots == 1 ? null : gpus.Where(g => g != gpu && Sirve(g) && g.MiB >= 2000).MaxBy(g => g.MiB);
            bool enGpu = Slots == 1 || otra != null, misma = false;
            // where llama.cpp was told to put the projector: --mmproj-device CUDAn / cpu, --no-mmproj-offload (the CPU)
            var mdev = V("-mmdev", "--mmproj-device");
            if (arg.Lista.Any(x => x.Opcion == "--no-mmproj-offload") || mdev is { } md0 && (md0.Equals("cpu", StringComparison.OrdinalIgnoreCase) || md0.Equals("none", StringComparison.OrdinalIgnoreCase)))
            { otra = null; enGpu = false; }
            else if (Cuda(gpus, mdev) is { } cg)
            {
                if (cg == gpu) { otra = null; enGpu = true; misma = Slots > 1; }
                else if (Sirve(cg)) { otra = cg; enGpu = true; }
                else Reg.Motor(Reg.T($"--mmproj-device {mdev}: Strata no puede leer imagenes en la {cg.Nombre}; se usa su regla", $"--mmproj-device {mdev}: Strata cannot read pictures on the {cg.Nombre}; its own rule is used"));
            }
            var v = new JsonObject { ["exe"] = aj.VisionExe, ["mmproj"] = mm, ["model"] = P("trunk40.gguf"), ["gpu"] = enGpu, ["max_tokens"] = arg.Entero("--image-max-tokens", Slots == 1 ? 1024 : 512) };
            if (otra != null) { v["elastic"] = false; v["env"] = new JsonObject { ["CUDA_VISIBLE_DEVICES"] = otra.Uuid }; }
            if (misma) v["elastic"] = false;          // several slots on the main card: the reader keeps its memory (the expert cache cannot shrink while they run)
            if (!enGpu) v["threads"] = Math.Max(2, Environment.ProcessorCount / 2);
            cfg["vision"] = v; a.Add("--vision"); Imagenes = true; donde = otra?.Nombre ?? (!enGpu ? Reg.T("la CPU", "the CPU") : misma ? Reg.T("la misma tarjeta", "the same GPU") : Reg.T("la misma tarjeta, a demanda", "the same GPU, on demand"));
        }
        cfg["args"] = new JsonArray(a.Select(x => (JsonNode)x!).ToArray());

        var reg = Path.Combine(AppContext.BaseDirectory, "registros"); Directory.CreateDirectory(reg);
        foreach (var v in new DirectoryInfo(reg).GetFiles().OrderByDescending(f => f.LastWriteTime).Skip(20)) try { v.Delete(); } catch { }
        Puerto = Procesos.PuertoLibre();
        var id = $"{DateTime.Now:yyyyMMdd-HHmmss}-{Puerto}";
        _registro = Path.Combine(reg, id + ".motor.log"); cfg["log"] = _registro;
        var fc = Path.Combine(reg, id + ".json"); File.WriteAllText(fc, cfg.ToJsonString(new() { WriteIndented = true }));

        Reg.Motor(Reg.T($"strata: {gpu.Nombre}, {Slots} agente(s) x {CtxPorSlot} de contexto, KV {kv}, MTP {(mtp ? "si" : "no")}, imagenes {(Imagenes ? "en " + donde : "no")}", $"strata: {gpu.Nombre}, {Slots} slot(s) x {CtxPorSlot} of context, KV {kv}, MTP {(mtp ? "on" : "off")}, images {(Imagenes ? "on " + donde : "off")}"));
        var i2 = Procesos.Info(aj.Python, [Path.Combine("serve", "server.py"), "--engine", "strata", "--config", fc, "--host", "127.0.0.1", "--port", Puerto.ToString()]);
        i2.WorkingDirectory = aj.StrataControl;
        var e = i2.Environment;
        e["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"; e["CUDA_VISIBLE_DEVICES"] = gpu.Uuid; e["PYTHONUTF8"] = "1"; e["PYTHONUNBUFFERED"] = "1"; e["STRATA_API_KEY"] = Clave;
        if (mtp) e["STRATA_SPEC_COST"] = "1";
        foreach (var (k, v) in aj.StrataEnv) e[k] = v;
        Proceso = Procesos.Lanzar(i2, l => { if (l.Trim().Length > 0) Reg.Linea("[strata] " + l.Replace("[strata] ", "").Trim()); });
    }

    // ------------------------------------------------------------ llama-server options -> Strata options
    private readonly Dictionary<string, JsonNode?> _cfgCc = [];
    private readonly List<string> _dos = [];     // an option with two values (--control-vector-layer-range A B)
    /// <summary>"0xFF" (llama.cpp's CPU mask) -> "0,1,...,7" (the logical processors), null if it is not a mask.</summary>
    private static string? Mascara(string m)
    {
        var h = m.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? m[2..] : m;
        if (h.Length == 0 || !Regex.IsMatch(h, "^[0-9a-fA-F]+$")) return null;
        var l = new List<int>();
        for (int i = 0; i < h.Length; i++)
        {
            int d = Convert.ToInt32(h[h.Length - 1 - i].ToString(), 16);
            for (int b = 0; b < 4; b++) if ((d >> b & 1) == 1) l.Add(i * 4 + b);
        }
        return l.Count > 0 ? string.Join(",", l) : null;
    }

    /// <summary>--chat-template-file / --chat-template with a Jinja text: Strata reads its template from the tokenizer folder, so a copy of that folder with
    /// this template is made for this start. A template name of llama.cpp (chatml, ...) has no file here: said in the log, the model's own is used.</summary>
    private void Plantilla(List<string> hecho, HashSet<string> usadas)
    {
        string? txt = null, de = null;
        if (V("--chat-template-file") is { } f && File.Exists(f)) { txt = File.ReadAllText(f); de = "--chat-template-file " + f; }
        else if (V("--chat-template") is { } t && t.Contains("{%")) { txt = t; de = "--chat-template (Jinja)"; }
        else if (V("--chat-template") is { } n) { usadas.Add("--chat-template"); Reg.Motor(Reg.T($"--chat-template {n}: Strata no tiene plantillas por nombre; usa la del modelo", $"--chat-template {n}: Strata has no templates by name; the model's own is used")); return; }
        if (txt == null) return;
        usadas.UnionWith(["--chat-template", "--chat-template-file"]);
        var src = Path.Combine(_dir, "pack", "tokenizer");
        // the folder is named by the template's content (SHA-256): the same template reuses it; those of other templates not used for a day are removed
        var id = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(txt)))[..16].ToLowerInvariant();
        var reg = Path.Combine(AppContext.BaseDirectory, "registros");
        var dst = Path.Combine(reg, "plantilla-" + id);
        try { foreach (var viejo in Directory.GetDirectories(reg, "plantilla-*")) if (!viejo.Equals(dst, StringComparison.OrdinalIgnoreCase)
                                                                                                && Directory.GetLastWriteTime(viejo) < DateTime.Now.AddDays(-1)) Directory.Delete(viejo, true); } catch { }
        Directory.CreateDirectory(dst); Directory.SetLastWriteTime(dst, DateTime.Now);       // in use: another server started today may still read its own
        foreach (var x in Directory.GetFiles(src)) File.Copy(x, Path.Combine(dst, Path.GetFileName(x)), true);
        File.WriteAllText(Path.Combine(dst, "chat_template.jinja"), txt);
        _tokenizer = dst; hecho.Add(de + " -> " + Reg.T("plantilla de esta sesion", "this start's template"));
    }
    private string? _tokenizer;

    private static IEnumerable<string> SinOpcion(List<string> l, string o)
    {
        for (int i = 0; i < l.Count; i++)
        {
            if (l[i] == o) { if (i + 1 < l.Count && !Argumentos.EsOpcion(l[i + 1])) i++; continue; }
            yield return l[i];
        }
    }

    private string? V(params string[] n) { for (int i = arg.Lista.Count - 1; i >= 0; i--) if (n.Contains(arg.Lista[i].Opcion)) return arg.Lista[i].Valor; return null; }
    private static string? Num(string? s) => s != null && double.TryParse(s, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out _) ? s : null;

    // options that the gateway, the helper or the code above already use, or that only place llama.cpp's tensors (Strata places its own)
    private static readonly HashSet<string> Usadas = new(StringComparer.Ordinal)
    {
        "-m", "--model", "-mm", "--mmproj", "--mmproj-device", "--no-mmproj", "--host", "--port", "--api-key", "--api-key-file", "--api-prefix", "-c", "--ctx-size",
        "-np", "--parallel", "-a", "--alias", "--image-max-tokens", "-ctk", "--cache-type-k", "-ctv", "--cache-type-v", "--spec-type", "-md", "--model-draft",
        "--spec-draft-model", "--temp", "--temperature", "--top-k", "--top-p", "--min-p", "--repeat-penalty", "--presence-penalty", "--frequency-penalty",
        "-n", "--predict", "--n-predict", "--reasoning-budget", "--chat-template-kwargs", "--kv-unified-per-slot", "--jinja", "--no-jinja", "--metrics", "--slots",
        "--no-slots", "--spec-default",
    };

    /// <summary>The llama-server options that have a Strata counterpart, as Strata options. Logs what it translates and what has no counterpart.</summary>
    private List<string> Traducir(List<string> a, bool df)
    {
        var r = new List<string>(); var hecho = new List<string>(); var usadas = new HashSet<string>(Usadas, StringComparer.Ordinal);
        void Si(string[] de, string a2, string? v, string? nota = null)
        {
            if (v == null) return;
            r.Add(a2); if (v != "") r.Add(v);
            foreach (var d in de) usadas.Add(d);
            var dado = de.FirstOrDefault(d => arg.Lista.Any(x => x.Opcion == d)) ?? de[0];
            hecho.Add($"{dado} {V(dado)}".Trim() + " -> " + $"{a2} {v}".Trim() + (nota != null ? " (" + nota + ")" : ""));
        }
        void Igual(string o) => Si([o], o, V(o));

        // speculation
        Si(["--spec-draft-n-max", "--draft-max", "--draft-n", "--draft"], "--spec", Num(V("--spec-draft-n-max", "--draft-max", "--draft-n", "--draft")));
        Si(["--spec-draft-p-min", "--draft-p-min"], df ? "--draft-conf" : "--spec-min-p", Num(V("--spec-draft-p-min", "--draft-p-min")));
        Si(["--spec-ngram-mod-n-match", "--spec-ngram-simple-size-n", "--spec-ngram-map-k-size-n", "--spec-ngram-map-k4v-size-n"], "--suffix-draft",
           Num(V("--spec-ngram-mod-n-match", "--spec-ngram-simple-size-n", "--spec-ngram-map-k-size-n", "--spec-ngram-map-k4v-size-n")));
        var lk = Num(V("--spec-ngram-mod-n-max", "--spec-ngram-simple-size-m", "--spec-ngram-map-k-size-m", "--spec-ngram-map-k4v-size-m"));
        Si(["--spec-ngram-mod-n-max", "--spec-ngram-simple-size-m", "--spec-ngram-map-k-size-m", "--spec-ngram-map-k4v-size-m"], "--lookup-max-t",
           lk == null ? null : Math.Clamp((int)double.Parse(lk, System.Globalization.CultureInfo.InvariantCulture), 0, 16).ToString(), Reg.T("maximo 16", "at most 16"));
        if (V("--spec-draft-sampling") is { } sm) Si(["--spec-draft-sampling"], sm.StartsWith("prob") ? "--coupled-draft" : "--no-coupled-draft", "");
        Si(["--spec-draft-vocab-file"], "--mtp-draft-vocab", V("--spec-draft-vocab-file") is { } vf && File.Exists(vf) ? vf : null);
        // CPU, prompt and caches
        // llama.cpp's -t counts every thread; Strata's host thread also works the pool, so the workers are one fewer
        Si(["-t", "--threads"], "--pool-workers", V("-t", "--threads") is { } th && int.TryParse(th, out var nth) && nth > 0 ? Math.Max(1, nth - 1).ToString() : null, Reg.T("+1 hilo principal", "+1 host thread"));
        // the prompt is computed in chunks of -ub (llama.cpp's physical batch); without -ub, of -b
        var pb = V("-ub", "--ubatch-size") != null ? new[] { "-ub", "--ubatch-size" } : ["-b", "--batch-size"];
        Si(pb, "--prefill", V(pb) is { } b && long.TryParse(b, out var nb) && nb >= 1 ? Math.Clamp(nb, 256, 32768).ToString() : null, Reg.T("de 256 a 32768", "256 to 32768"));
        // CPU cores of the expert pool: -C mask / -Cr range
        if (V("-Cr", "--cpu-range") is { } cr2 && Regex.IsMatch(cr2, @"^\d+-\d+$")) Si(["-Cr", "--cpu-range"], "--pool-cores", cr2);
        else if (V("-C", "--cpu-mask") is { } cm && Mascara(cm) is { } lc) Si(["-C", "--cpu-mask"], "--pool-cores", lc);
        // how the weights are held: mmap -> the files mapped; mlock -> a page-locked copy (the default: Strata's resident arena)
        var lm = V("-lm", "--load-mode")?.ToLowerInvariant();
        if (lm == "mmap") Si(["-lm", "--load-mode"], "--mmap-experts", "");
        else if (lm == "mlock" || arg.Lista.Any(x => x.Opcion == "--mlock")) Si(lm == "mlock" ? ["-lm", "--load-mode"] : ["--mlock"], "--resident-experts", "");
        else if (lm != null) usadas.UnionWith(["-lm", "--load-mode"]);
        usadas.UnionWith(["--mmap", "--no-mmap", "-ub", "--ubatch-size", "-b", "--batch-size"]);
        Si(["-cms", "--checkpoint-min-step"], "--prompt-cache-every", Num(V("-cms", "--checkpoint-min-step")));
        Si(["-cram", "--cache-ram"], "--conversation-cache-mib", V("-cram", "--cache-ram") is { } cr && long.TryParse(cr, out var ncr) && ncr >= 0 ? ncr.ToString() : null);
        Si(["-ctxcp", "--ctx-checkpoints", "--swa-checkpoints"], "--prompt-cache", Num(V("-ctxcp", "--ctx-checkpoints", "--swa-checkpoints")));
        if (arg.Lista.Any(x => x.Opcion == "--no-cache-prompt")) Si(["--no-cache-prompt"], "--prompt-cache", "0");     // after -ctxcp: no cache wins
        Si(["-fitt", "--fit-target"], "--vram-reserve-mib", V("-fitt", "--fit-target") is { } ft && long.TryParse(ft.Split(',')[0], out var nft) && nft >= 0 ? nft.ToString() : null);
        // context extension and control vectors: same names in Strata
        foreach (var o in new[] { "--rope-scaling", "--rope-scale", "--rope-freq-base", "--rope-freq-scale", "--yarn-orig-ctx", "--yarn-ext-factor",
                                  "--yarn-attn-factor", "--yarn-beta-fast", "--yarn-beta-slow" }) Igual(o);
        // control vectors: they can be repeated (each one goes as it is), and the range takes two values
        foreach (var (o, v) in arg.Lista.Where(x => x.Opcion is "--control-vector" or "--control-vector-scaled" && x.Valor != null))
        { _dos.AddRange([o, v!]); usadas.Add(o); hecho.Add($"{o} {v}"); }
        int lr = arg.Crudos.LastIndexOf("--control-vector-layer-range");
        if (lr >= 0 && lr + 2 < arg.Crudos.Count) { _dos.AddRange(["--control-vector-layer-range", arg.Crudos[lr + 1], arg.Crudos[lr + 2]]); usadas.Add("--control-vector-layer-range"); hecho.Add("--control-vector-layer-range " + arg.Crudos[lr + 1] + " " + arg.Crudos[lr + 2]); }

        // server settings
        if (Num(V("--sleep-idle-seconds")) is { } si && double.Parse(si, System.Globalization.CultureInfo.InvariantCulture) > 0)
        { _cfgCc["idle_unload_s"] = JsonValue.Create(double.Parse(si, System.Globalization.CultureInfo.InvariantCulture)); usadas.Add("--sleep-idle-seconds"); hecho.Add($"--sleep-idle-seconds {si} -> idle_unload_s"); }
        var ef = V("--reasoning-effort")?.ToLowerInvariant(); var rea = V("-rea", "--reasoning")?.ToLowerInvariant();
        var nivel = rea == "off" ? "off" : ef switch { "none" or "off" or "minimal" => "off", "low" => "low", "medium" or "high" => "high", "xhigh" or "max" => "xhigh", _ => null };
        if (nivel != null)
        {
            _cfgCc["reasoning_effort"] = nivel; usadas.UnionWith(["--reasoning-effort", "-rea", "--reasoning"]);
            hecho.Add($"{(rea == "off" ? "--reasoning off" : "--reasoning-effort " + ef)} -> reasoning_effort {nivel}" + (ef == "medium" ? Reg.T(" (Strata no tiene medium)", " (Strata has no medium)") : ""));
        }
        else if (rea is "on" or "auto") usadas.UnionWith(["-rea", "--reasoning"]);
        Plantilla(hecho, usadas);

        // any Strata option as --strata-<option> [value]; any key of its server config as --strata-set key=value
        for (int i = 0; i < arg.Crudos.Count; i++)
        {
            var x = arg.Crudos[i];
            if (!x.StartsWith("--strata-")) continue;
            string? v = i + 1 < arg.Crudos.Count && !Argumentos.EsOpcion(arg.Crudos[i + 1]) ? arg.Crudos[++i] : null;
            usadas.Add(x);
            if (x == "--strata-set")
            {
                var kv = v?.Split('=', 2);
                if (kv is not { Length: 2 } || kv[0].Trim() == "") { Reg.Motor("--strata-set " + v + Reg.T(": se espera clave=valor", ": key=value expected")); continue; }
                JsonNode? val; try { val = JsonNode.Parse(kv[1]); } catch { val = JsonValue.Create(kv[1]); }
                _cfgCc[kv[0].Trim()] = val; hecho.Add($"--strata-set {kv[0].Trim()}={kv[1]}");
                continue;
            }
            var o2 = "--" + x["--strata-".Length..];
            r.Add(o2); if (v != null) r.Add(v);
            hecho.Add($"{x} {v}".Trim() + " -> " + $"{o2} {v}".Trim());
        }

        if (hecho.Count > 0) Reg.Motor(Reg.T("opciones pasadas a Strata: ", "options passed to Strata: ") + string.Join(" · ", hecho));
        // one value per option: the last one wins (a --strata-<option> after the translated one, --no-cache-prompt after -ctxcp)
        var grupos = new List<List<string>>();
        foreach (var x in r) { if (Argumentos.EsOpcion(x) || grupos.Count == 0) grupos.Add([x]); else grupos[^1].Add(x); }
        var ultimo = grupos.Select((g, i) => (g[0], i)).GroupBy(t => t.Item1).ToDictionary(g => g.Key, g => g.Max(t => t.i));
        r = grupos.Where((g, i) => ultimo[g[0]] == i).SelectMany(g => g).ToList();
        foreach (var o in new[] { "-dev", "--device", "-ts", "--tensor-split", "-mg", "--main-gpu", "-mmdev", "--mmproj-device", "--mmproj-offload", "--no-mmproj-offload", "-s", "--seed",
                                  "-j", "--json-schema", "-jf", "--json-schema-file", "-l", "--logit-bias" }) usadas.Add(o);
        var sin = arg.Lista.Select(x => x.Opcion).Where(o => !usadas.Contains(o) && !Regex.IsMatch(o, @"^--(no-)?(ui|webui|tools|chat-template|reasoning-format|path$|media-path|mcp|props$|agent)")).Distinct().ToList();
        if (sin.Count > 0) Reg.Motor(Reg.T("sin equivalente en Strata (las decide el): ", "no Strata counterpart (it decides them itself): ") + string.Join(" ", sin));
        return r;
    }

    private static void Poner(List<string> a, string[] nuevos, ref int i)
    {
        var o = nuevos[i]; string? v = i + 1 < nuevos.Length && !Argumentos.EsOpcion(nuevos[i + 1]) ? nuevos[++i] : null;
        int j = a.IndexOf(o);
        if (j >= 0) { a.RemoveAt(j); if (j < a.Count && !Argumentos.EsOpcion(a[j])) a.RemoveAt(j); }
        a.Add(o); if (v != null) a.Add(v);
    }

    // ------------------------------------------------------------ any other model: Strata's own run config
    private JsonObject? _generico;
    private int _bloques;
    private string? _rc;

    private static string? Valor(JsonArray a, string o) { for (int i = a.Count - 2; i >= 0; i--) if (a[i]?.ToString() == o) return a[i + 1]?.ToString(); return null; }

    /// <summary>The run config Strata wrote for this model file (strata launch --model-path / setup): the newest one whose --native, --model or model path is this file.</summary>
    private static string? ConfigDeStrata(string modelo)
    {
        var raiz = Environment.GetEnvironmentVariable("STRATA_HOME") is { Length: > 0 } h ? h : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Strata");
        var dirs = new[] { Path.Combine(raiz, "install"), Path.Combine(raiz, "launch"), Path.Combine(raiz, "state", "launch"),
                           Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "Strata", "launch") };
        var full = Path.GetFullPath(modelo);
        foreach (var f in dirs.Where(Directory.Exists).SelectMany(d => Directory.GetFiles(d, "*.json", SearchOption.TopDirectoryOnly)).OrderByDescending(File.GetLastWriteTimeUtc))
            try
            {
                var t = File.ReadAllText(f);
                if (!t.Contains("\"args\"")) continue;
                var j = JsonNode.Parse(t) as JsonObject; if (j?["args"] is not JsonArray a) continue;
                var nat = Valor(a, "--native") ?? Valor(a, "--model") ?? j["model_path"]?.ToString() ?? j["model"]?.ToString();
                if (nat != null && string.Equals(Path.GetFullPath(nat), full, StringComparison.OrdinalIgnoreCase)) return f;
            }
            catch { }
        return null;
    }

    private void ArrancarGenerico()
    {
        var cfg = (JsonObject)_generico!.DeepClone();
        var a = cfg["args"]!.AsArray().Select(x => x?.ToString() ?? "").ToList();
        var mias = new List<string>();
        // what the command line sets: the context per slot, and any Strata option (--strata-<option>) or server key (--strata-set)
        if (arg.Entero("--ctx-size", 0) > 0) mias.AddRange(["--max-context", CtxPorSlot.ToString()]);
        for (int i = 0; i < arg.Crudos.Count; i++)
        {
            var x = arg.Crudos[i]; if (!x.StartsWith("--strata-") || x == "--strata-config") { if (x == "--strata-config") i++; continue; }
            string? v = i + 1 < arg.Crudos.Count && !Argumentos.EsOpcion(arg.Crudos[i + 1]) ? arg.Crudos[++i] : null;
            if (x == "--strata-set")
            {
                var kv = v?.Split('=', 2); if (kv is not { Length: 2 }) continue;
                JsonNode? val; try { val = JsonNode.Parse(kv[1]); } catch { val = JsonValue.Create(kv[1]); }
                cfg[kv[0].Trim()] = val; continue;
            }
            mias.Add("--" + x["--strata-".Length..]); if (v != null) mias.Add(v);
        }
        for (int i = 0; i < mias.Count; i++) Poner(a, [.. mias], ref i);
        cfg["args"] = new JsonArray(a.Select(x => (JsonNode)x!).ToArray());
        if (mias.Count > 0)
        {
            var ua = cfg["user_args"] as JsonArray ?? new JsonArray();
            foreach (var x in mias) ua.Add((JsonNode)JsonValue.Create(x)!);
            cfg["user_args"] = ua;
            Reg.Motor(Reg.T("opciones pasadas a Strata: ", "options passed to Strata: ") + string.Join(" ", mias));
        }
        cfg["parallel"] = Slots; cfg["open_browser"] = false; cfg["model_name"] = Alias;
        // the cards llama.cpp was told to use (--device, -ts with a share, -mg the main one): Strata's layer split over them, Main last
        // (its "gpu" list in stage order). Only when the command line names more than one card; else the run config's own choice.
        var gpus = Tarjetas();
        var lista = gpus;
        if (V("-dev", "--device") is { } dv && !dv.Equals("none", StringComparison.OrdinalIgnoreCase))
        {
            var dd = dv.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).Select(x => Cuda(gpus, x)).ToList();
            lista = dd.All(x => x != null) ? dd! : gpus;
        }
        var cand = lista;
        if (V("-ts", "--tensor-split") is { } ts)
        {
            var w = ts.Split(new[] { ',', '/' }, StringSplitOptions.TrimEntries).Select(x => double.TryParse(x, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var f) ? f : 0).ToList();
            var con = lista.Where((g, i) => i < w.Count && w[i] > 0).ToList();
            if (con.Count > 0) cand = con;
        }
        if (V("-dev", "--device") != null && cand.Count >= 2)
        {
            Gpu? main = V("-mg", "--main-gpu") is { } mg && int.TryParse(mg, out var im) && im >= 0 && im < lista.Count && cand.Contains(lista[im]) ? lista[im] : cand.MaxBy(g => g.MiB);
            var orden = cand.Where(g => g != main).OrderBy(g => g.MiB).Append(main!).ToList();
            cfg["gpu"] = new JsonArray(orden.Select(g => (JsonNode)JsonValue.Create(g.Indice)!).ToArray());
            cfg["gpu_order"] = "as_given";
            cfg.Remove("gpu_roles");
            // the share of each card, as llama.cpp splits: -ts, or the cards' memory when there is no -ts. Strata's "layer_split" is the first layer
            // of each later card in stage order (helpers first, Main last), e.g. "6" = layers 0-5 on the helper and 6-23 on Main. Its own "auto"
            // leaves a small card empty, which is not what was asked for.
            if (_bloques > 1)
            {
                var wts = V("-ts", "--tensor-split") is { } t2 ? t2.Split(new[] { ',', '/' }, StringSplitOptions.TrimEntries).Select(x => double.TryParse(x, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var f) ? f : 0).ToList() : null;
                double Peso(Gpu g) { int i = lista.IndexOf(g); return wts != null && i >= 0 && i < wts.Count ? wts[i] : g.MiB; }
                double tot = orden.Sum(Peso);
                var k = orden.Select(g => Math.Max(1, (int)Math.Round(_bloques * Peso(g) / tot))).ToList();
                k[^1] += _bloques - k.Sum();                                   // the rounding goes to Main
                while (k[^1] < 1) { int j = k.FindIndex(x => x > 1); if (j < 0) break; k[j]--; k[^1]++; }
                var starts = new List<int>(); int acc = 0;
                for (int i = 0; i < k.Count - 1; i++) { acc += k[i]; starts.Add(acc); }
                cfg["layer_split"] = string.Join(",", starts);
                Reg.Motor(Reg.T($"reparto de capas: {string.Join(", ", orden.Select((g, i) => $"{g.Nombre} {k[i]}"))} de {_bloques}", $"layer split: {string.Join(", ", orden.Select((g, i) => $"{g.Nombre} {k[i]}"))} of {_bloques}"));
            }
            Reg.Motor(Reg.T($"tarjetas: {string.Join(" + ", orden.Select(g => g.Nombre))} (la ultima es la principal)", $"cards: {string.Join(" + ", orden.Select(g => g.Nombre))} (the last one is Main)"));
        }
        var reg = Path.Combine(AppContext.BaseDirectory, "registros"); Directory.CreateDirectory(reg);
        Puerto = Procesos.PuertoLibre();
        var id = $"{DateTime.Now:yyyyMMdd-HHmmss}-{Puerto}";
        _registro = Path.Combine(reg, id + ".motor.log"); cfg["log"] = _registro;
        var fc = Path.Combine(reg, id + ".json"); File.WriteAllText(fc, cfg.ToJsonString(new() { WriteIndented = true }));
        Reg.Motor(Reg.T($"strata ({cfg["arch"]}): {Slots} agente(s), {CtxPorSlot} de contexto, imagenes {(Imagenes ? "si" : "no")}", $"strata ({cfg["arch"]}): {Slots} slot(s), {CtxPorSlot} of context, images {(Imagenes ? "on" : "off")}"));
        var i2 = Procesos.Info(aj.Python, [Path.Combine("serve", "server.py"), "--engine", "strata", "--config", fc, "--host", "127.0.0.1", "--port", Puerto.ToString()]);
        i2.WorkingDirectory = aj.StrataControl;
        var e = i2.Environment;
        // the cards as Strata's own launch saw them (all of them, in PCI order): the run config's GPU choice refers to them
        e["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"; e.Remove("CUDA_VISIBLE_DEVICES"); e["PYTHONUTF8"] = "1"; e["PYTHONUNBUFFERED"] = "1"; e["STRATA_API_KEY"] = Clave;
        foreach (var (k, v) in aj.StrataEnv) e[k] = v;
        Proceso = Procesos.Lanzar(i2, l => { if (l.Trim().Length > 0) Reg.Linea("[strata] " + l.Replace("[strata] ", "").Trim()); });
    }

    public string UltimoError()
    {
        try
        {
            using var f = new FileStream(_registro, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            f.Seek(-Math.Min(f.Length, 4000), SeekOrigin.End);
            return new StreamReader(f).ReadToEnd().Split('\n').LastOrDefault(l => l.Trim().Length > 0)?.Trim() ?? "";
        }
        catch { return ""; }
    }
}
