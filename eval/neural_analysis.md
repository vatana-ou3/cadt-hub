### Where dense, hybrid and reranking help, and where they don't

**Headline: none of them beats BM25 overall on this collection.** Hybrid (RRF) is statistically tied with BM25 (it wins slightly more queries than it loses and has the best P@5 and MAP). Dense alone and hybrid + rerank are significantly worse on nDCG@10. That's the opposite of the usual web-search picture, and the reasons are specific to a course archive.

**Where they help: wording that differs from the documents.**
- `why avoid 3d pie charts`: the *no_3d* chapter explains why 3D is harmful, but says "3D plots" and "distortion" rather than repeating the query. Dense and hybrid find it and related pie-chart chapters higher.
- `tf-idf bag of words lab`, `word embeddings skip gram`, `binary to hexadecimal conversion`: the right notebooks and exercises describe the technique in their own words ("represent each document using raw word counts"), so meaning-based matching adds relevant documents that lexical matching ranks lower.
- **Task queries** improve with all three methods (see the by-type table): they describe an activity, not a title.

**Where they hurt: what makes BM25 strong here.**
1. **Exact titles and Moodle stubs.** Juniors often type what a file is *called*. BM25 with the title boost finds *Lab2-Array2D_Submission* for `2d array in c` and *Function in C programming* for its query almost by construction. A title-only stub ("Lab2-Array2D_Submission. Moodle assign in Advanced Programming.") gives an embedding model little meaning to match, so dense loses these (q12 is its single largest loss), and navigational queries drop from perfect.
2. **Programming-language and symbol confusion.** In embedding space, "array in C" is close to R and NumPy arrays: *R in Action* and *Applied Statistics with R* rise to the top for `2d array in c`. Lexically, the query's other words keep the C material ahead. Single letters, codes and exact numbers (`C`, `8085`) are what lexical search handles and embeddings blur.
3. **Textbook bias gets worse.** MaxP already favours books with hundreds of passages (§7, mechanism 2). With dense similarity *every* passage of a statistics textbook is "somewhat similar" to a statistics query, so books gain even more chances to win. For `standard deviation and variance dispersion` (q07), *Statistical Methods* and *Applied Statistics with R* move up, and the focused *Lecture 1.1* and the title-only *Lesson4 Measures of dispersion* video drop out of the top 6.
4. **Coarse ordering within a topic.** For `phishing and malware attacks` (q24), every dense result is about cybersecurity, but it ranks general introductions first and the focused *Attacks, Concepts and Techniques* falls out of the top 6. A small embedding model knows the topic but not which document is *most* about the specific terms. BM25's term weights do that well.
5. **The reranker's training data doesn't match.** `ms-marco-MiniLM` was trained on web search: short, clean prose passages answering a question. Course passages are slides, R Markdown with code and figure markup, and notebooks. It scores the polished prose of *R in Action* above the markup-heavy but exactly right *pitfalls_of_color_use* and *color_basics* chapters (q27 is its largest loss), and it can't see that a 6-word Moodle stub is the requested assignment. Giving it each document's best lexical *and* best dense passage helped (the BPE lab moved up), but not enough.

**Cost.** BM25 answers in about a millisecond, and dense and hybrid in tens of milliseconds once the model is loaded. The reranker needs well over a second per query on CPU, for worse results.

**Language.** `bge-small-en-v1.5` is English-only, so Khmer passages (the Khmer statistics and discrete maths notes, the difficult-conversations handout) are embedded poorly. The multilingual `intfloat/multilingual-e5-small` is supported (`CADTHUB_DENSE_MODEL`) and is the natural next experiment.

**Decisions.**
- The app keeps **BM25 as the default**. Dense, Hybrid and Hybrid + rerank are offered as options for comparison.
- **RAG retrieval uses hybrid.** Gemini reads the top 5 passages, and hybrid has the best P@5 while staying fast. Rerank isn't used.
- **To make neural retrieval win here**, the evidence points to fixing the inputs rather than swapping models: strip code and figure markup before embedding, keep the title boost in the fusion (RRF currently ignores how *strong* BM25's title match is), add a length prior against textbooks, and fine-tune or choose a reranker on course-like data.
