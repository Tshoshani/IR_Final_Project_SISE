
from flask import Flask, request, jsonify
import os
import re
import math
import pickle
from collections import Counter, defaultdict
from functools import lru_cache
from google.cloud import storage

import nltk
from nltk.corpus import stopwords

from inverted_index_gcp import InvertedIndex


# ============================================================================
# CONFIGURATION & CONSTANTS
# ============================================================================

BUCKET_NAME = "211822457"

# Where our files are stored in the bucket
BASE_DIR_BODY = os.environ.get("BODY_BASE_DIR", "postings_gcp")
INDEX_NAME_BODY = os.environ.get("BODY_INDEX_NAME", "index")

# Title and anchor indices
BASE_DIR_TITLE = os.environ.get("TITLE_BASE_DIR", "postings_title")
INDEX_NAME_TITLE = os.environ.get("TITLE_INDEX_NAME", "title_index")

BASE_DIR_ANCHOR = os.environ.get("ANCHOR_BASE_DIR", "postings_anchor")
INDEX_NAME_ANCHOR = os.environ.get("ANCHOR_INDEX_NAME", "anchor_index")

# Extra data files we use
TITLES_PKL_PATH = os.environ.get("TITLES_PKL_PATH", "titles.pkl")       # dict: {wiki_id:int -> title:str}
PAGERANK_PKL_PATH = os.environ.get("PAGERANK_PKL_PATH", "pagerank.pkl") # dict: {wiki_id:int -> float}
PAGEVIEWS_PKL_PATH = os.environ.get("PAGEVIEWS_PKL_PATH", "pageviews.pkl") # dict: {wiki_id:int -> int}

# Default doc count may be used for the idf scale
DEFAULT_N_DOCS = int(os.environ.get("N_DOCS", "6000000"))

# BM25 parameters
BM25_K1 = 1.5
BM25_B = 0.75


# ============================================================================
# TOKENIZATION 
# ============================================================================

RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

# Load stopwords
try:
    english_stopwords = frozenset(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords', quiet=True)
    english_stopwords = frozenset(stopwords.words('english'))

corpus_stopwords = frozenset([
    "category", "references", "also", "external", "links",
    "may", "first", "see", "history", "people", "one", "two",
    "part", "thumb", "including", "second", "following",
    "many", "however", "would", "became"
])

ALL_STOPWORDS = english_stopwords.union(corpus_stopwords)


def tokenize(text: str):
    """Tokenizer: lowercase, regex tokens, remove stopwords. no stemming."""
    if not text:
        return []
    return [
        token.group()
        for token in RE_WORD.finditer(text.lower())
        if token.group() not in ALL_STOPWORDS
    ]


def _safe_log(x: float) -> float:
    """log of x, or 0 if x is negative/zero"""
    return math.log(x) if x > 0 else 0.0


@lru_cache(maxsize=8)
def _load_index(base_dir: str, name: str):
    """
    Loads the InvertedIndex
    """
    if not BUCKET_NAME:
        return None
    try:
        return InvertedIndex.read_index(base_dir=base_dir, name=name, bucket_name=BUCKET_NAME)
    except Exception:
        return None


@lru_cache(maxsize=8)
def _load_pickle(path_in_bucket: str):
    """Loads a pickle from the bucket"""
    if not BUCKET_NAME:
        return None
    try:
        # load the pickle file directly from gcs
        from google.cloud import storage
        client = storage.Client()
        bucket = client.bucket(BUCKET_NAME)
        blob = bucket.blob(path_in_bucket)
        if not blob.exists():
            return None
        with blob.open("rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _get_titles():
    """Returns the TITELS dictionary mapping doc_id to title string."""
    return TITLES if isinstance(TITLES, dict) else {}


def _get_pagerank():
    """Returns the PAGERANK dictionary mapping doc_id to PageRank score."""
    return PAGERANK if isinstance(PAGERANK, dict) else {}


def _get_pageviews():
    """Returns the PAGEVIEWS dictionary mapping doc_id to pageview count."""
    return PAGEVIEWS if isinstance(PAGEVIEWS, dict) else {}


def _tfidf_cosine_body(query: str, topk: int = 100):
    """
    Minimal TF-IDF cosine similarity using BODY index.
    If index isn't loaded yet -> returns [].
    """
    idx = _load_index(BASE_DIR_BODY, INDEX_NAME_BODY)
    if idx is None:
        return []

    q_tokens = tokenize(query)
    if not q_tokens:
        return []

    titles = _get_titles()

    # Count query terms
    q_tf = Counter(q_tokens)

    # Use df from index
    N = DEFAULT_N_DOCS

    # Build candidate docs from postings of query terms
    scores = defaultdict(float)     # dot product
    doc_norm2 = defaultdict(float)  # for cosine normalization
    q_norm2 = 0.0

    for term, tf_q in q_tf.items():
        df = idx.df.get(term, 0)
        if df == 0:
            continue
        idf = _safe_log((N + 1) / (df + 1))  # smoothed idf

        w_q = tf_q * idf
        q_norm2 += w_q * w_q

        pl = idx.read_a_posting_list(BASE_DIR_BODY, term, bucket_name=BUCKET_NAME)
        # pl: list of (doc_id, tf)
        for doc_id, tf in pl:
            w_d = tf * idf
            scores[doc_id] += w_d * w_q
            doc_norm2[doc_id] += w_d * w_d

    if not scores:
        return []

    q_norm = math.sqrt(q_norm2) if q_norm2 > 0 else 1.0

    # cosine score
    for doc_id in list(scores.keys()):
        d_norm = math.sqrt(doc_norm2.get(doc_id, 0.0)) or 1.0
        scores[doc_id] = scores[doc_id] / (d_norm * q_norm)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:topk]
    # Return (wiki_id, title)
    return [(str(doc_id), titles.get(int(doc_id), "")) for doc_id, _ in ranked]

def _bm25_body_no_dl(query: str, topk: int = 80, k1: float = 1.5):
    """
    BM25 scoring using only tf and df (no doc length normalization).
    This is fast, requires only posting lists and df. Usually ranks  better than our raw tf-idf.
    """
    idx = _load_index(BASE_DIR_BODY, INDEX_NAME_BODY)
    if idx is None:
        return []

    q_tokens = tokenize(query)[:8]  # Limit to 8 terms for speed
    if not q_tokens:
        return []

    q_tf = Counter(q_tokens)
    N = DEFAULT_N_DOCS
    scores = defaultdict(float)

    for term, _ in q_tf.items():
        df = idx.df.get(term, 0)
        if df == 0:
            continue

        # BM25 IDF (+1 smoothing)
        idf = math.log(1 + (N - df + 0.5) / (df + 0.5))

        pl = idx.read_a_posting_list(BASE_DIR_BODY, term, bucket_name=BUCKET_NAME)
        for doc_id, tf in pl:
            tf_component = (tf * (k1 + 1)) / (tf + k1)
            scores[int(doc_id)] += idf * tf_component

    if not scores:
        return []

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:topk]
    return ranked  # list of (doc_id, score)

def _rerank_with_title_and_pagerank(query: str, ranked_docs, topk: int = 100,
                                   title_boost: float = 1.8, pr_boost: float = 0.08):
    """
    Rerank results by adding bonus for title matches and pagerank 
    Args:
        query: Search query string
        ranked_docs: List of (doc_id, score) tuples
        topk: Max number of results to return
        title_boost: Weight for boosting title term match (default 1.8)
        pr_boost: Weight for boosting PageRank (default 0.08)
    Returns:
        List of (doc_id, combined_score) tuples, sorted by score descending
    """
    titles = _get_titles()
    pr = _get_pagerank()
    q_terms = set(tokenize(query))

    rescored = []
    for doc_id, score in ranked_docs:
        title = titles.get(int(doc_id), "")
        t_terms = set(tokenize(title))
        overlap = len(q_terms & t_terms)  # distinct term overlap in title

        # pagerank bonus- values are large numbers so we scaled down with log 
        pr_val = pr.get(int(doc_id), 0.0)
        pr_bonus = pr_boost * math.log1p(pr_val)

        new_score = score + title_boost * overlap + pr_bonus
        rescored.append((str(doc_id), new_score))

    rescored.sort(key=lambda x: x[1], reverse=True)
    return rescored[:topk]




def _binary_rank_by_distinct_matches(query: str, idx: InvertedIndex, base_dir: str, topk=None):
    """
    For title/anchor endpoints:
    Rank by number of distinct query words that appear in doc (binary per term).
    If topk is None, returns ALL ranked.
    """
    if idx is None:
        return []

    q_tokens = list(dict.fromkeys(tokenize(query)))  # unique tokens
    if not q_tokens:
        return []

    titles = _get_titles()

    match_counts = defaultdict(int)
    for term in q_tokens:
        if idx.df.get(term, 0) == 0:
            continue
        pl = idx.read_a_posting_list(base_dir, term, bucket_name=BUCKET_NAME)
        # count each term once per doc
        for doc_id, _tf in pl:
            match_counts[int(doc_id)] += 1

    if not match_counts:
        return []

    ranked = sorted(match_counts.items(), key=lambda x: (x[1], x[0]), reverse=True)
    if topk is not None:
        ranked = ranked[:topk]
    return [(str(doc_id), titles.get(int(doc_id), "")) for doc_id, _ in ranked]


class MyFlaskApp(Flask):
    """Flask application subclass for search engine."""
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)


def load_pickle_from_gcs(bucket_name: str, blob_name: str):
    """Load and deserialize a pickle file from Google Cloud Storage.
    Args:
        bucket_name: Name of the GCS bucket
        blob_name: Path to the pickle file within the bucket
    Returns:
        Deserialized Python object from the pickle file
    """
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    data = blob.download_as_bytes()
    return pickle.loads(data)


app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False
WIKI_BUCKET = os.environ.get("WIKI_BUCKET", "").strip() or BUCKET_NAME
PAGERANK = {}
TITLES = {}
PAGEVIEWS = {}
if WIKI_BUCKET:
    try:
        TITLES = load_pickle_from_gcs(WIKI_BUCKET, "titles.pkl")
        PAGERANK = load_pickle_from_gcs(WIKI_BUCKET, "pagerank.pkl")
        PAGEVIEWS = load_pickle_from_gcs(WIKI_BUCKET, "pageviews.pkl")
        print(f"Loaded titles={len(TITLES)}, pagerank={len(PAGERANK)}, pageviews={len(PAGEVIEWS)}")
    except Exception as e:
        print("ERROR loading data:", e)




@app.route("/search")
def search():
    ''' Returns up to a 100 of your best search results for the query. This is 
        the place to put forward your best search engine, and you are free to
        implement the retrieval whoever you'd like within the bound of the 
        project requirements (efficiency, quality, etc.). That means it is up to
        you to decide on whether to use stemming, remove stopwords, use 
        PageRank, query expansion, etc.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each 
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    # Getting candidates from BM25
    cands = _bm25_body_no_dl(query, topk=150)   # optimized candidate count
    # Reranking with title + pagerank (limit to top 80 for speed)
    cands = cands[:80]
    reranked = _rerank_with_title_and_pagerank(query, cands, topk=100)
    titles = _get_titles()
    res = [(doc_id, titles.get(int(doc_id), "")) for doc_id, _ in reranked]
 
    # END SOLUTION
    return jsonify(res)

@app.route("/search_body")
def search_body():
    ''' Returns up to a 100 search results for the query using TFIDF AND COSINE
        SIMILARITY OF THE BODY OF ARTICLES ONLY. DO NOT use stemming. DO USE the 
        staff-provided tokenizer from Assignment 3 (GCP part) to do the 
        tokenization and remove stopwords. 

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search_body?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each 
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    res = _tfidf_cosine_body(query, topk=100)

    # END SOLUTION
    return jsonify(res)

@app.route("/search_title")
def search_title():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE TITLE of articles, ordered in descending order of the NUMBER OF 
        DISTINCT QUERY WORDS that appear in the title. DO NOT use stemming. DO 
        USE the staff-provided tokenizer from Assignment 3 (GCP part) to do the 
        tokenization and remove stopwords. For example, a document 
        with a title that matches two distinct query words will be ranked before a 
        document with a title that matches only one distinct query word, 
        regardless of the number of times the term appeared in the title (or 
        query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_title?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    idx_title = _load_index(BASE_DIR_TITLE, INDEX_NAME_TITLE)
    if idx_title is None:
        # If title index not available- return empty results 
        return jsonify(res)
    res = _binary_rank_by_distinct_matches(query, idx_title, BASE_DIR_TITLE, topk=None)

    # END SOLUTION
    return jsonify(res)

@app.route("/search_anchor")
def search_anchor():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE ANCHOR TEXT of articles, ordered in descending order of the 
        NUMBER OF QUERY WORDS that appear in anchor text linking to the page. 
        DO NOT use stemming. DO USE the staff-provided tokenizer from Assignment 
        3 (GCP part) to do the tokenization and remove stopwords. For example, 
        a document with a anchor text that matches two distinct query words will 
        be ranked before a document with anchor text that matches only one 
        distinct query word, regardless of the number of times the term appeared 
        in the anchor text (or query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_anchor?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    idx_anchor = _load_index(BASE_DIR_ANCHOR, INDEX_NAME_ANCHOR)
    if idx_anchor is None:
        # If anchor index not available- return empty results 
        return jsonify(res)
    res = _binary_rank_by_distinct_matches(query, idx_anchor, BASE_DIR_ANCHOR, topk=None)

    # END SOLUTION
    return jsonify(res)

@app.route("/get_pagerank", methods=['POST'])
def get_pagerank():
    ''' Returns PageRank values for a list of provided wiki article IDs. 

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pagerank
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pagerank', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of floats:
          list of PageRank scores that correrspond to the provided article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    res = [float(PAGERANK.get(int(wid), 0.0)) for wid in wiki_ids]

    # END SOLUTION
    return jsonify(res)

@app.route("/get_pageview", methods=['POST'])
def get_pageview():
    ''' Returns the number of page views that each of the provide wiki articles
        had in August 2021.

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pageview
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pageview', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ints:
          list of page view numbers from August 2021 that correrspond to the 
          provided list article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    pv = _get_pageviews()
    res = [int(pv.get(int(wid), 0)) for wid in wiki_ids]

    # END SOLUTION
    return jsonify(res)

def run(**options):
    """Run the Flask application"""
    app.run(**options)

if __name__ == '__main__':
    # run the Flask RESTful API, make the server publicly available (host='0.0.0.0') on port 8080
    app.run(host='0.0.0.0', port=8080, debug=True)
