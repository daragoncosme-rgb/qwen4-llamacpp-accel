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
        foreach (var f in new[] { aj.Python, aj.StrataExe, Path.Combine(aj.StrataControl, "serve", "server.py") })
            if (!File.Exists(f)) throw new NoPuede(Reg.T("falta ", "missing: ") + f);
        Modelo = arg.Valor("--model") ?? throw new NoPuede(Reg.T("no se indico el modelo (-m)", "no model given (-m)"));
        if (!File.Exists(Modelo)) throw new NoPuede(Reg.T("no existe el modelo ", "the model does not exist: ") + Modelo);
        Dictionary<string, object> g;
        try { g = Gguf.Leer(Modelo); } catch (Exception e) { throw new NoPuede(Reg.T("no se pudo leer el GGUF: ", "cannot read the GGUF: ") + e.Message); }
        long N(string k) => g.TryGetValue("qwen4exp." + k, out var v) && v is long n ? n : 0;
        var arq = g.GetValueOrDefault("general.architecture") as string ?? "?";
        if (arq != "qwen4exp" || N("embedding_length") != 2048 || N("expert_count") != 256)
            throw new NoPuede(Reg.T($"este modelo ({arq}) no es Qwen4-35B-A3B", $"this model ({arq}) is not Qwen4-35B-A3B"));
        var m = Regex.Match(Modelo, @"-00001-of-(\d{5})\.gguf$", RegexOptions.IgnoreCase);
        _ple = m.Success ? Modelo[..m.Index] + $"-00002-of-{m.Groups[1].Value}.gguf" : "";
        if (!File.Exists(_ple)) throw new NoPuede(Reg.T("falta la segunda parte del modelo (la tabla PLE)", "the second part of the model (the PLE table) is missing"));
        Alias = (arg.Valor("--alias") ?? Path.GetFileName(Modelo)).Split(',')[0];

        Slots = (int)Math.Clamp(arg.Entero("--parallel", 1), 1, 8);
        long c = arg.Entero("--ctx-size", 0);
        if (c <= 0) c = Math.Min(65536L * Slots, 262144);
        CtxPorSlot = Math.Clamp(c / Slots, 4096, 1048576);             // llama.cpp splits -c among the slots; Strata takes it per slot
    }

    // ------------------------------------------------------------ prepare (once per model)
    public void Preparar(CancellationToken ct)
    {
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
    // this Strata package needs Turing or newer; no Pascal/Maxwell
    private static bool Sirve(Gpu g) => !Regex.IsMatch(g.Nombre, @"GTX (9|10)\d\d|GT \d|\bP\d{3,4}\b|TITAN X", RegexOptions.IgnoreCase);

    // ------------------------------------------------------------ start
    public void Arrancar()
    {
        var gpus = Tarjetas();
        var gpu = gpus.Where(Sirve).MaxBy(g => g.MiB) ?? throw new NoPuede(Reg.T("no hay una NVIDIA compatible con Strata", "no NVIDIA GPU that Strata supports"));
        if (gpu.MiB < 6000) throw new NoPuede(Reg.T($"la {gpu.Nombre} tiene poca memoria para Strata", $"the {gpu.Nombre} has too little memory for Strata"));
        string P(string f) => Path.Combine(_dir, f);
        bool mtp = Slots == 1 && Directory.Exists(P("mtp-rt"));
        var kv = (arg.Valor("--cache-type-k") ?? "q8_0").ToLowerInvariant() switch { "f16" or "bf16" or "f32" => "fp16", "q4_0" => "q4_0", _ => "int8" };
        var a = new List<string>
        {
            "--pack", P("pack"), "--native", P("trunk40.gguf"), "--native-dense-gguf", P("trunk40.gguf"), "--ple-gguf", _ple, "--expert-profile", P("profile.bin"),
            "--expert-cache", "auto", "--prefill", "4096", "--vram-reserve-mib", "512", "--kv", kv, "--max-context", CtxPorSlot.ToString(),
        };
        // the part of the context that is seldom read goes to RAM: more room for experts on the GPU
        long residente = Slots == 1 ? 32768 : 16384;
        if (CtxPorSlot > residente * 3 / 2) a.AddRange(["--kv-resident", residente.ToString()]);
        a.AddRange(mtp ? ["--mtp", P("mtp-rt"), "--spec", "3", "--spec-min-p", "0.5"] : ["--spec", "2"]);
        for (int i = 0; i < aj.StrataArgs.Length; i++) Poner(a, aj.StrataArgs, ref i);

        var cfg = new JsonObject
        {
            ["exe"] = aj.StrataExe, ["arch"] = "qwen4exp_q4_lite", ["backend"] = "cuda", ["model_name"] = Alias, ["cwd"] = _dir, ["tokenizer"] = P(Path.Combine("pack", "tokenizer")),
            ["drafting"] = mtp ? "mtp" : "off", ["open_browser"] = false,
            // our values win over the automatic adjustments of its server
            ["user_args"] = new JsonArray("--vram-reserve-mib", a[a.IndexOf("--vram-reserve-mib") + 1]),
        };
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
            bool enGpu = Slots == 1 || otra != null;
            var v = new JsonObject { ["exe"] = aj.VisionExe, ["mmproj"] = mm, ["model"] = P("trunk40.gguf"), ["gpu"] = enGpu, ["max_tokens"] = arg.Entero("--image-max-tokens", Slots == 1 ? 1024 : 512) };
            if (otra != null) { v["elastic"] = false; v["env"] = new JsonObject { ["CUDA_VISIBLE_DEVICES"] = otra.Uuid }; }
            if (!enGpu) v["threads"] = Math.Max(2, Environment.ProcessorCount / 2);
            cfg["vision"] = v; a.Add("--vision"); Imagenes = true; donde = Slots == 1 ? Reg.T("la misma tarjeta, a demanda", "the same GPU, on demand") : otra?.Nombre ?? Reg.T("la CPU", "the CPU");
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

    private static void Poner(List<string> a, string[] nuevos, ref int i)
    {
        var o = nuevos[i]; string? v = i + 1 < nuevos.Length && !Argumentos.EsOpcion(nuevos[i + 1]) ? nuevos[++i] : null;
        int j = a.IndexOf(o);
        if (j >= 0) { a.RemoveAt(j); if (j < a.Count && !Argumentos.EsOpcion(a[j])) a.RemoveAt(j); }
        a.Add(o); if (v != null) a.Add(v);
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
