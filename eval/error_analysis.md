### Why these queries fail: four mechanisms

**1. Acronyms the collection doesn't spell out (q36 `CA project report`, q18 `byte pair encoding`).**
`CA` means *Computer Architecture* to a CADT student, but no document says "CA", so only "project report" scores, and the Advanced Programming and NLP project pages rank right behind the right one. q18 is the mirror image: the focused lab is titled *Lab2B_Tokenization_MM_**BPE***, so the spelled-out query gets no title boost, and "byte" and "encoding" also match the cloud-computing book (bytes of data) and the communication readings (encoding a message). TF-IDF suffers more there (nDCG 0.62), because short passages with one of those words get high cosine scores.
*Fixes:* a small query-time synonym list for course and technique acronyms (`ca → computer architecture`, `bpe ↔ byte pair encoding`), the sidebar course filter, or dense retrieval (milestone 7), which can match "byte pair encoding" to "BPE" through meaning rather than spelling.

**2. Textbook bias (q27 `how to choose colors for a chart`, q06 `measures of central tendency …`).**
Documents are ranked by their single best passage (MaxP). A 1,000-page textbook has hundreds of passages, and therefore hundreds of chances to contain one that uses all the query words. *Statistical Methods and Data Analysis* ranks 1st for q06 and 2nd for q27, above the focused lesson (*Lesson3 Measures of Central Tendency*) and chapter (*color_basics*) a junior wants. The guidelines grade textbooks at most 1, so this costs nDCG.
*Fixes:* a document-length prior or a mild penalty that grows with the number of passages; aggregating the top-*k* passages instead of the single best; or the title boost (raising it to 1.0 already moved *color_basics* up, see §6b).

**3. Stop-word list and stemmer conflating different concepts (q04 `t test for independent samples`).**
NLTK's stop-word list contains the single letter `t` (from contractions like "don't"), so the query becomes "test independent samples". The Porter stemmer then maps both *independent* and *independence* to `independ`. Chi-square material about the "test of **independence**" (*Lecture 06*, *Additional Reading - Chi-square*, *Lab 06*) ranks 3rd–5th for a question about two-sample t-tests.
*Fixes:* join `t-test`/`t test` into one token, like the `a/b` fix, or drop single letters from the stop-word list; a proximity or phrase boost so "independent samples" as a pair outweighs scattered matches. Stemming itself shouldn't be turned off: overall it helps more queries than it hurts (§5).

**4. Generic words in task queries (q14 `pointer lab submission`, q15 `tf-idf bag of words lab`).**
"Lab" and "submission" occur in six assignment titles in Advanced Programming alone, and "lab" in every Cloud Computing assignment stub. TF-IDF in particular ranks the 6-word stubs *Lab 1 … Lab 4* (Cloud Computing) high, because cosine favours very short texts (see `eval/ranking_comparison.md`). Both methods put the right lab first, but the rest of the top 10 is filled with the wrong course's labs.
*Fixes:* the title boost already rewards the specific word ("Pointer"). A course filter, or ranking course-coherent results together, would remove the rest.

### What these errors say about the methods

- **Vocabulary mismatch, not scoring, is the main remaining error.** Three of the four mechanisms are about words: acronyms, a stop-word that matters, and a stem shared by two concepts. That's the limit of lexical retrieval, and it's what milestone 7's dense and hybrid retrieval is meant to address. Exact codes such as `8085` are something lexical search should keep handling.
- **BM25's length normalisation and saturation are why it beats TF-IDF on long and conceptual queries**, but MaxP reintroduces a length bias at the document level (mechanism 2). Fixing that is about aggregation, not the scoring function.
- **Fixing a failure needs a before/after on all queries.** The `a/b` fix changed exactly one query, and the title-weight sweep showed that a change helping some queries (weight 2.0 for q25, q29) can badly hurt others (q04, q28).
