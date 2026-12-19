Information Retrieval Project
Work in teams of up to five members to define a project topic related to the course. Your system must bring together the main methods learned in class, from data collection to retrieval, evaluation, and a live demonstration.

Project Criteria
Data collection and crawling: You can obtain a focused dataset from Kaggle, Hugging Face or collect Web pages from permitted websites. Demonstrate responsible crawling, remove duplicates, and record document sources and links.

Preprocessing and indexing: Clean and prepare the text using tokenization and normalization, with stop-word removal or stemming where suitable. Build an inverted index and support Boolean queries using AND, OR, and NOT.

Classical search methods: Implement TF-IDF, cosine similarity, and BM25. Compare how they rank documents for the same queries and explain the main differences.

Web graph analysis (If applicable): Build a directed graph from links between pages. Apply PageRank and HITS, then explain which pages receive high scores and why.

Evaluation and experiments: Create test queries and relevance labels. Measure search quality using Precision, Recall, F1, and other metrics, such as MAP and NDCG, depending on your application. Compare methods on the same test set and discuss weak or incorrect results.

Working search application: Build a simple interface where users can enter queries, view ranked results and source links, and try different search methods. Demonstrate the complete system working.

Modern retrieval and RAG (bonus): Use embeddings for dense search, combine lexical and dense results in hybrid search, try reranking, and build a simple RAG example with sources. Explain where these methods help and where they do not.

Submit the source code and run instructions, dataset and source details, test queries and relevance labels, evaluation results, and slides. Each member must explain their own work, justify key choices, and answer questions about the complete system.