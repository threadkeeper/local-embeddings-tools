using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

public sealed class MiniLmEmbedder : IDisposable
{
    private readonly BertTokenizer _tokenizer;
    private readonly InferenceSession _session;
    private const int MaxLength = 128;
    public const int Dimensions = 384;

    public MiniLmEmbedder(string modelsDir)
    {
        var vocabPath = Path.Combine(modelsDir, "minilm", "vocab.txt");
        var modelPath = Path.Combine(modelsDir, "minilm", "model.onnx");

        _tokenizer = BertTokenizer.Create(vocabPath);
        _session = new InferenceSession(modelPath);
    }

    public float[] GenerateEmbeddings(string inputSentence)
    {
        var ids = _tokenizer.EncodeToIds(inputSentence, addSpecialTokens: true)
                            .Take(MaxLength).ToList();
        int realTokenCount = ids.Count;
        while (ids.Count < MaxLength) ids.Add(0);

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
            NamedOnnxValue.CreateFromTensor("token_type_ids", new DenseTensor<long>(new[] { 1, MaxLength }))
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
