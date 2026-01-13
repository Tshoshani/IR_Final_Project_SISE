Wikipedia Search Engine - Information Retrieval Final Project

** OverView **

This project implements a full search engine for the English Wikipedia corpus.
The engine indexes Wikipedia articles, stores the index in Google Cloud Storage (GCP), and exposes a Flask
based search API that supports multiple ranking signals and efficient query processing.
The system is designed to meet all project constraints, including scalability, efficiency, and
ranking quality, and is deployable on a Google Compute Engine instance.

###################################################################

** Repository Structure **

 - search_frontend.py
 - inverted_index_gcp.py
 - run_frontend_in_colab.ipynb
 - run_frontend_in_gcp.sh
 - startup_script_gcp.sh
 - test_gcp_search.py
 - README.md

 ###################################################################

** Main Components **

1. search_frontend.py - Search API and Ranking Logic

This is the main entry point of the search engine.
It implements a Flask web server that receives search queries and returns ranked Wikipedia articles.

Responsibilities:

- Load inverted indexes and metadata from GCP
- Handle HTTP requests (/search, /search_title, /search_anchor, etc.)
- Process and tokenize queries
- Rank documents using multiple retrieval signals
- Merge and normalize ranking scores
- Return top-k document IDs with titles

Key Functionalities: 

- Cosine similarity with TF-IDF over article body
- Binary matching over article titles
- Binary matching over anchor text
- PageRank based ranking
- Page views based ranking
- Efficient posting list access via inverted_index_gcp.py

2. inverted_index_gcp.py - Index Storage and Access Layer

This module handles all interactions with Google Cloud Storage.

Responsibilities:
- Reading posting lists from GCP buckets
- Loading serialized inverted indexes (index.pkl)
- Efficiently fetching term statistics (DF, TF, postings)
- Abstracting away GCP I/O logic from the search layer
This separation ensures that search_frontend.py focuses purely on retrieval logic while storage concerns are handled independently.

3. Index and Metadata Files (Stored in GCP)

These files are not stored in the repository, but are loaded dynamically at runtime from a public GCP bucket:
- Inverted index shards (posting lists)
- titles.pkl - mapping from document ID to article title
- pagerank.pkl - precomputed PageRank scores
- Page views data - used as an additional ranking signal

4. Deployment and Execution Scripts:

 - run_frontend_in_colab.ipynb
    - Used for local development and debugging
    - Demonstrates how to run the Flask server in Colab
    - Allows interactive testing of queries before deployment

 - run_frontend_in_gcp.sh
    - Deploys the search engine to a Google Compute Engine VM
    - Configures environment variables
    - Starts the Flask server on a public IP

 - startup_script_gcp.sh
    - VM initialization script
    - Installs required Python packages and dependencies
    - Ensures consistent environment setup on GCP

5. test_gcp_search.py - Performance Measurement and Evaluation

This file was created specifically to measure and analyze the search engine's performance.

Purpose:
- Testing the deployed search engine on Google Cloud via its public endpoint.

It sends a fixed set of queries using HTTP requests and measures end to end response time,
including handling queries that exceed the 35 second timeout.
The script also performs basic sanity checks on the returned results by collecting score
statistics (average, min, max) and identifying failed or zero score responses.
This file was added to evaluate runtime compliance and stability of the live system.


###################################################################

** Ranking Flow **

1) User submits a query via HTTP
2) Query is tokenized and normalized
3) Relevant posting lists are retrieved from GCP
4) Multiple ranking scores are computed:
  - TF-IDF cosine similarity
  - Title match score
  - Anchor text score
  - PageRank score
  - Page views score
5) Scores are normalized and combined
6) Top-k document IDs are selected
7) Document titles are fetched and returned to the user

###################################################################

** Design Principles **

 - Separation of concerns: indexing, storage, retrieval, and evaluation are cleanly separated
 - Scalability: index stored externally in GCP
 - Efficiency: optimized posting access and score computation
 - Reproducibility: deterministic ranking logic and documented evaluation process
 - Compliance: fully aligned with project rules (no external services at query time)

 ###################################################################

 - Names and Ids:
    - Tomer Shoshani 211822457
    - Shay Zilbershmidt 206579674