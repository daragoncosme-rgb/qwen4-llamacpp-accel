using System.Text;

namespace MotorDual;

/// <summary>Scalar metadata of a GGUF: just enough to know whether Strata can run the model.</summary>
public static class Gguf
{
    public static Dictionary<string, object> Leer(string f)
    {
        var d = new Dictionary<string, object>();
        using var r = new BinaryReader(new FileStream(f, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 20));
        if (r.ReadUInt32() != 0x46554747) throw new InvalidDataException("no es un GGUF");
        r.ReadUInt32(); r.ReadUInt64(); ulong n = r.ReadUInt64();
        for (ulong i = 0; i < n; i++)
        {
            var k = Texto(r); var t = r.ReadUInt32();
            if (k.StartsWith("tokenizer.")) break;                      // only the large lists follow
            var v = Valor(r, t); if (v != null) d[k] = v;
        }
        return d;
    }
    private static string Texto(BinaryReader r) => Encoding.UTF8.GetString(r.ReadBytes(checked((int)r.ReadUInt64())));
    private static object? Valor(BinaryReader r, uint t)
    {
        switch (t)
        {
            case 0: return (long)r.ReadByte(); case 1: return (long)r.ReadSByte(); case 2: return (long)r.ReadUInt16(); case 3: return (long)r.ReadInt16();
            case 4: return (long)r.ReadUInt32(); case 5: return (long)r.ReadInt32(); case 6: return (double)r.ReadSingle(); case 7: return r.ReadByte() != 0;
            case 8: return Texto(r); case 10: return (long)r.ReadUInt64(); case 11: return r.ReadInt64(); case 12: return r.ReadDouble();
            case 9: { var et = r.ReadUInt32(); var n = r.ReadUInt64(); for (ulong i = 0; i < n; i++) Valor(r, et); return null; }
            default: throw new InvalidDataException("tipo de metadato desconocido");
        }
    }

    /// <summary>A dummy model (one tiny layer) with the tokenizer and the chat template of the real one, for the llama.cpp helper.
    /// If the helper mapped the real model, Windows would serialize the unbuffered reads of the PLE table that Strata does (3 to 4 times slower).</summary>
    public static void Auxiliar(string origen, string destino)
    {
        using var f = new FileStream(origen, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 20); using var r = new BinaryReader(f);
        if (r.ReadUInt32() != 0x46554747) throw new InvalidDataException("no es un GGUF");
        r.ReadUInt32(); r.ReadUInt64(); ulong n = r.ReadUInt64();
        var trozos = new List<byte[]>(); long vocab = 0;
        for (ulong i = 0; i < n; i++)
        {
            long a = f.Position; var k = Texto(r); var t = r.ReadUInt32();
            if (k == "tokenizer.ggml.tokens") { long q = f.Position; r.ReadUInt32(); vocab = (long)r.ReadUInt64(); f.Position = q; }
            Valor(r, t);
            if (!k.StartsWith("tokenizer.")) continue;
            long b = f.Position; f.Position = a; trozos.Add(r.ReadBytes(checked((int)(b - a)))); f.Position = b;
        }
        if (vocab == 0) throw new InvalidDataException("el GGUF no trae tokenizador");
        const int E = 32; var tmp = destino + ".tmp";
        using (var w = new BinaryWriter(new FileStream(tmp, FileMode.Create, FileAccess.Write)))
        {
            void S(string x) { var b = Encoding.UTF8.GetBytes(x); w.Write((ulong)b.Length); w.Write(b); }
            void U(string k, uint v) { S(k); w.Write(4u); w.Write(v); }
            (string, long[])[] ts =
            [
                ("token_embd.weight", [E, vocab]), ("output_norm.weight", [E]), ("blk.0.attn_norm.weight", [E]), ("blk.0.attn_q.weight", [E, E]), ("blk.0.attn_k.weight", [E, E]), ("blk.0.attn_v.weight", [E, E]),
                ("blk.0.attn_output.weight", [E, E]), ("blk.0.ffn_norm.weight", [E]), ("blk.0.ffn_gate.weight", [E, E]), ("blk.0.ffn_down.weight", [E, E]), ("blk.0.ffn_up.weight", [E, E]),
            ];
            w.Write(0x46554747u); w.Write(3u); w.Write((ulong)ts.Length); w.Write((ulong)(10 + trozos.Count));
            S("general.architecture"); w.Write(8u); S("llama"); S("general.name"); w.Write(8u); S("auxiliar del motor doble");
            U("llama.context_length", 1048576); U("llama.embedding_length", E); U("llama.block_count", 1); U("llama.feed_forward_length", E); U("llama.attention.head_count", 1); U("llama.rope.dimension_count", E); U("llama.vocab_size", (uint)vocab);
            S("llama.attention.layer_norm_rms_epsilon"); w.Write(6u); w.Write(1e-5f);
            foreach (var b in trozos) w.Write(b);
            long Bytes(long[] d) => d.Aggregate(4L, (x, y) => x * y); long Al(long x) => (x + 31) / 32 * 32;
            long off = 0; foreach (var (k, d) in ts) { S(k); w.Write((uint)d.Length); foreach (var x in d) w.Write((ulong)x); w.Write(0u); w.Write((ulong)off); off += Al(Bytes(d)); }
            w.Flush(); w.BaseStream.SetLength(Al(w.BaseStream.Position) + off);       // all weights are zero: it never generates text
        }
        File.Move(tmp, destino, true);
    }
}
