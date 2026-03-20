// --- Model selection via command-line argument ---
var modelChoice = args.Length > 0 ? args[0].ToLowerInvariant() : "minilm";
var modelsDir = Path.Combine(AppContext.BaseDirectory, "models");

switch (modelChoice)
{
    case "minilm":
        RunMiniLM(modelsDir);
        break;
    case "bge":
        RunBGE(modelsDir);
        break;
    case "afrie5":
        RunAfriE5(modelsDir);
        break;
    default:
        Console.WriteLine("Usage: dotnet run -- <minilm|bge|afrie5>");
        Console.WriteLine("  minilm  - all-MiniLM-L6-v2 (384-dim, English-focused)");
        Console.WriteLine("  bge     - BGE-base-en-v1.5 (768-dim, English, ada-002 replacement)");
        Console.WriteLine("  afrie5  - AfriE5-Large-instruct (1024-dim, African languages)");
        return;
}

// =====================================================================
// MiniLM demo
// =====================================================================

static void RunMiniLM(string modelsDir)
{
    Console.WriteLine($"=== all-MiniLM-L6-v2 ({MiniLmEmbedder.Dimensions} dimensions) ===\n");

    using var embedder = new MiniLmEmbedder(modelsDir);

    string[] sentences =
    [
        "The weather is lovely today.",
        "It's so sunny outside!",
        "He drove to the stadium.",
        "Cats are wonderful pets."
    ];

    var embeddings = new List<(string Text, float[] Embedding)>();
    foreach (var sentence in sentences)
    {
        var embedding = embedder.GenerateEmbeddings(sentence);
        embeddings.Add((sentence, embedding));
        Console.WriteLine($"Embedded: \"{sentence}\" → [{embedding.Length} dimensions]");
    }

    EmbeddingHelpers.PrintSimilarities(embeddings);
}

// =====================================================================
// BGE demo
// =====================================================================

static void RunBGE(string modelsDir)
{
    Console.WriteLine($"=== BGE-base-en-v1.5 ({BgeEmbedder.Dimensions} dimensions) ===\n");

    using var embedder = new BgeEmbedder(modelsDir);

    const string queryPrefix = "Represent this sentence for searching relevant passages: ";

    string[] queries =
    [
        queryPrefix + "What is the capital of France?",
        queryPrefix + "How does photosynthesis work?",
    ];

    string[] documents =
    [
        "Paris is the capital and most populous city of France.",
        "Photosynthesis is the process by which plants convert sunlight into energy.",
        "The Great Wall of China is visible from space.",
        "Machine learning is a subset of artificial intelligence.",
    ];

    Console.WriteLine("--- Query Embeddings ---");
    var queryEmbeddings = new List<(string Text, float[] Embedding)>();
    foreach (var q in queries)
    {
        var embedding = embedder.GenerateEmbeddings(q);
        var display = q.Replace(queryPrefix, "[query] ");
        queryEmbeddings.Add((display, embedding));
        Console.WriteLine($"Embedded: \"{display}\" → [{embedding.Length} dimensions]");
    }

    Console.WriteLine("\n--- Document Embeddings ---");
    var docEmbeddings = new List<(string Text, float[] Embedding)>();
    foreach (var doc in documents)
    {
        var embedding = embedder.GenerateEmbeddings(doc);
        docEmbeddings.Add((doc, embedding));
        Console.WriteLine($"Embedded: \"{doc}\" → [{embedding.Length} dimensions]");
    }

    EmbeddingHelpers.PrintQueryDocSimilarities(queryEmbeddings, docEmbeddings);
}

// =====================================================================
// AfriE5 demo
// =====================================================================

static void RunAfriE5(string modelsDir)
{
    Console.WriteLine($"=== AfriE5-Large-instruct ({AfriE5Embedder.Dimensions} dimensions) ===\n");

    using var embedder = new AfriE5Embedder(modelsDir);

    const string queryPrefix = "Instruct: Retrieve sentences that are semantically consistent with the input.\nQuery: ";

    string[] queries =
    [
        queryPrefix + "What is the capital of Nigeria?",
        queryPrefix + "Hali ya hewa ikoje leo?",
    ];

    string[] documents =
    [
        "Abuja is the capital city of Nigeria.",
        "Leo kuna jua kali sana.",
        "IKapa lidolophu elikhulu eMzantsi Afrika.",
        "Ẹkọ ni ilu nla julọ ni Naijiria.",
    ];

    Console.WriteLine("--- Query Embeddings ---");
    var queryEmbeddings = new List<(string Text, float[] Embedding)>();
    foreach (var q in queries)
    {
        var embedding = embedder.GenerateEmbeddings(q);
        var display = q.Replace(queryPrefix, "[query] ");
        queryEmbeddings.Add((display, embedding));
        Console.WriteLine($"Embedded: \"{display}\" → [{embedding.Length} dimensions]");
    }

    Console.WriteLine("\n--- Document Embeddings ---");
    var docEmbeddings = new List<(string Text, float[] Embedding)>();
    foreach (var doc in documents)
    {
        var embedding = embedder.GenerateEmbeddings(doc);
        docEmbeddings.Add((doc, embedding));
        Console.WriteLine($"Embedded: \"{doc}\" → [{embedding.Length} dimensions]");
    }

    EmbeddingHelpers.PrintQueryDocSimilarities(queryEmbeddings, docEmbeddings);
}
