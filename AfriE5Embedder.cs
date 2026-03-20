using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

public sealed class AfriE5Embedder : IDisposable
{
    private readonly SentencePieceTokenizer _tokenizer;
    private readonly InferenceSession _session;
    private const int MaxLength = 512;
    public const int Dimensions = 1024;

    public AfriE5Embedder(string modelsDir)
    {
        var spModelPath = Path.Combine(modelsDir, "afrie5", "sentencepiece.bpe.model");
        var modelPath = Path.Combine(modelsDir, "afrie5", "model.onnx");

        using var spStream = File.OpenRead(spModelPath);
        _tokenizer = SentencePieceTokenizer.Create(spStream, true, true);
        _session = new InferenceSession(modelPath);
    }

    public float[] GenerateEmbeddings(string inputSentence)
    {
        var ids = _tokenizer.EncodeToIds(inputSentence).Take(MaxLength).ToList();
        int realTokenCount = ids.Count;
        while (ids.Count < MaxLength) ids.Add(1); // XLM-RoBERTa pad token ID = 1

        var inputIds = new DenseTensor<long>(new[] { 1, MaxLength });
        var attention = new DenseTensor<long>(new[] { 1, MaxLength });

        for (int i = 0; i < MaxLength; i++)
        {
            inputIds[0, i] = ids[i];
            attention[0, i] = i < realTokenCount ? 1 : 0;
        }

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIds),
            NamedOnnxValue.CreateFromTensor("attention_mask", attention),
        };

        using var results = _session.Run(inputs);
        var tokenEmbeddings = results.First().AsTensor<float>();
        return MeanPoolAndNormalize(tokenEmbeddings, attention);
    }

    private static float[] MeanPoolAndNormalize(Tensor<float> tokenEmbeddings, DenseTensor<long> attentionMask)
    {
        int seqLen = tokenEmbeddings.Dimensions[1];
        int hidden = tokenEmbeddings.Dimensions[2];

        var pooled = new float[hidden];
        float count = 0;

        for (int t = 0; t < seqLen; t++)
        {
            if (attentionMask[0, t] == 0) continue;
            count++;
            for (int h = 0; h < hidden; h++)
                pooled[h] += tokenEmbeddings[0, t, h];
        }

        if (count > 0)
            for (int h = 0; h < hidden; h++)
                pooled[h] /= count;

        double norm = 0;
        for (int h = 0; h < hidden; h++) norm += pooled[h] * pooled[h];
        norm = Math.Sqrt(norm);
        if (norm > 0)
            for (int h = 0; h < hidden; h++)
                pooled[h] = (float)(pooled[h] / norm);

        return pooled;
    }

    public void Dispose() => _session.Dispose();
}
