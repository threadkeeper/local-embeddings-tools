public static class EmbeddingHelpers
{
    public static float CosineSimilarity(float[] a, float[] b)
    {
        double dot = 0, normA = 0, normB = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }
        return (float)(dot / (Math.Sqrt(normA) * Math.Sqrt(normB)));
    }

    public static void PrintSimilarities(List<(string Text, float[] Embedding)> embeddings)
    {
        Console.WriteLine("\n=== Cosine Similarities ===");
        for (int i = 0; i < embeddings.Count; i++)
        {
            for (int j = i + 1; j < embeddings.Count; j++)
            {
                var sim = CosineSimilarity(embeddings[i].Embedding, embeddings[j].Embedding);
                Console.WriteLine($"  \"{embeddings[i].Text}\" <-> \"{embeddings[j].Text}\": {sim:F4}");
            }
        }
    }

    public static void PrintQueryDocSimilarities(
        List<(string Text, float[] Embedding)> queries,
        List<(string Text, float[] Embedding)> documents)
    {
        Console.WriteLine("\n=== Query-Document Cosine Similarities ===");
        foreach (var (qText, qEmb) in queries)
        {
            foreach (var (dText, dEmb) in documents)
            {
                var sim = CosineSimilarity(qEmb, dEmb);
                Console.WriteLine($"  {qText}\n    <-> \"{dText}\": {sim:F4}");
            }
            Console.WriteLine();
        }
    }
}
