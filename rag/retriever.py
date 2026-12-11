"""Local TF-IDF vector retrieval with reusable hash-keyed JSON cache.
These are lexical vector representations, not neural sentence embeddings.
"""
from pathlib import Path
import hashlib, json, re
import numpy as np
from scipy.sparse import csr_matrix

try:
    from sklearn.feature_extraction.text import TfidfVectorizer, TfidfTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    _HAS_SKLEARN = True
except (ImportError, OSError):
    _HAS_SKLEARN = False

_ENGLISH_STOP_WORDS = frozenset({
    "a", "about", "above", "across", "after", "afterwards", "again", "against", "all",
    "almost", "alone", "along", "already", "also", "although", "always", "am", "among",
    "amongst", "amoungst", "amount", "an", "and", "another", "any", "anyhow", "anyone",
    "anything", "anyway", "anywhere", "are", "around", "as", "at", "back", "be", "became",
    "because", "become", "becomes", "becoming", "been", "before", "beforehand", "behind",
    "being", "below", "beside", "besides", "between", "beyond", "bill", "both", "bottom",
    "but", "by", "call", "can", "cannot", "cant", "co", "con", "could", "couldnt", "cry",
    "de", "describe", "detail", "do", "done", "down", "due", "during", "each", "eg",
    "eight", "either", "eleven", "else", "elsewhere", "empty", "enough", "etc", "even",
    "ever", "every", "everyone", "everything", "everywhere", "except", "few", "fifteen",
    "fifty", "fill", "find", "fire", "first", "five", "for", "former", "formerly", "forty",
    "found", "four", "from", "front", "full", "further", "get", "give", "go", "had",
    "has", "hasnt", "have", "he", "hence", "her", "here", "hereafter", "hereby", "herein",
    "hereupon", "hers", "herself", "him", "himself", "his", "how", "however", "hundred",
    "i", "ie", "if", "in", "inc", "indeed", "interest", "into", "is", "it", "its",
    "itself", "keep", "last", "latter", "latterly", "least", "less", "ltd", "made",
    "many", "may", "me", "meanwhile", "might", "mill", "mine", "more", "moreover", "most",
    "mostly", "move", "much", "must", "my", "myself", "name", "namely", "neither",
    "never", "nevertheless", "next", "nine", "no", "nobody", "none", "noone", "nor",
    "not", "nothing", "now", "nowhere", "of", "off", "often", "on", "once", "one",
    "only", "onto", "or", "other", "others", "otherwise", "our", "ours", "ourselves",
    "out", "over", "own", "part", "per", "perhaps", "please", "put", "rather", "re",
    "same", "see", "seem", "seemed", "seeming", "seems", "serious", "several", "she",
    "should", "show", "side", "since", "sincere", "six", "sixty", "so", "some",
    "somehow", "someone", "something", "sometime", "sometimes", "somewhere", "still",
    "such", "system", "take", "ten", "than", "that", "the", "their", "them",
    "themselves", "then", "thence", "there", "thereafter", "thereby", "therefore",
    "therein", "thereupon", "these", "they", "thick", "thin", "third", "this", "those",
    "though", "three", "through", "throughout", "thru", "thus", "to", "together", "too",
    "top", "toward", "towards", "twelve", "twenty", "two", "un", "under", "until", "up",
    "upon", "us", "very", "via", "was", "we", "well", "were", "what", "whatever",
    "when", "whence", "whenever", "where", "whereafter", "whereas", "whereby",
    "wherein", "whereupon", "wherever", "whether", "which", "while", "whither", "who",
    "whoever", "whole", "whom", "whose", "why", "will", "with", "within", "without",
    "would", "yet", "you", "your", "yours", "yourself", "yourselves",
})
_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


class _FallbackTfidfVectorizer:
    """Pure-NumPy/SciPy TF-IDF fallback when scikit-learn DLLs are blocked."""

    def __init__(self, vocabulary=None, idf=None):
        self.vocabulary_ = dict(vocabulary) if vocabulary is not None else {}
        self.idf_ = np.asarray(idf, dtype=float) if idf is not None else np.array([], dtype=float)

    def _tokenize(self, text: str) -> list[str]:
        tokens = [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _ENGLISH_STOP_WORDS]
        bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
        return tokens + bigrams

    def fit_transform(self, texts: list[str]) -> csr_matrix:
        tokenized = [self._tokenize(t) for t in texts]
        vocab_terms = sorted({term for doc in tokenized for term in doc})
        self.vocabulary_ = {term: idx for idx, term in enumerate(vocab_terms)}
        n_docs = len(tokenized)
        width = len(self.vocabulary_)
        df = np.zeros(width, dtype=float)
        for doc in tokenized:
            for term in set(doc):
                df[self.vocabulary_[term]] += 1.0
        self.idf_ = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        return self.transform(texts, _tokenized=tokenized)

    def transform(self, texts: list[str], _tokenized=None) -> csr_matrix:
        tokenized = _tokenized if _tokenized is not None else [self._tokenize(t) for t in texts]
        width = len(self.vocabulary_)
        data, indices, indptr = [], [], [0]
        for doc in tokenized:
            counts: dict[int, float] = {}
            for term in doc:
                idx = self.vocabulary_.get(term)
                if idx is not None:
                    counts[idx] = counts.get(idx, 0.0) + 1.0
            if counts:
                cols = sorted(counts)
                vals = np.array([counts[c] * self.idf_[c] for c in cols], dtype=float)
                norm = float(np.linalg.norm(vals))
                if norm > 0:
                    vals /= norm
                indices.extend(cols)
                data.extend(vals.tolist())
            indptr.append(len(data))
        return csr_matrix(
            (np.asarray(data, dtype=float), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
            shape=(len(tokenized), width),
        )


def _restore_vectorizer(vocabulary: dict, idf: list):
    if _HAS_SKLEARN:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words='english', vocabulary=vocabulary)
        vectorizer.fixed_vocabulary_ = True
        vectorizer.vocabulary_ = vocabulary
        vectorizer._tfidf = TfidfTransformer()
        vectorizer._tfidf.idf_ = np.asarray(idf, dtype=float)
        return vectorizer
    return _FallbackTfidfVectorizer(vocabulary=vocabulary, idf=idf)


def _fit_vectorizer(texts: list[str]):
    if _HAS_SKLEARN:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words='english')
        return vectorizer, vectorizer.fit_transform(texts)
    vectorizer = _FallbackTfidfVectorizer()
    return vectorizer, vectorizer.fit_transform(texts)


def _cosine_sim(qv: csr_matrix, matrix: csr_matrix) -> np.ndarray:
    if _HAS_SKLEARN:
        return cosine_similarity(qv, matrix).ravel()
    return (qv @ matrix.T).toarray().ravel()
ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'knowledge_base'
CACHE=ROOT/'cache'/'policy_vectors.json'
CHUNK_WORDS=240

def chunk_text(text:str, chunk_words:int=CHUNK_WORDS)->list[str]:
    words=text.split()
    return [' '.join(words[i:i+chunk_words]) for i in range(0,len(words),chunk_words)]

def _load_chunks():
    rows=[]
    for path in sorted(DOCS.glob('*.txt')):
        for index,chunk in enumerate(chunk_text(path.read_text(encoding='utf-8'))):
            rows.append({'source':path.name,'chunk_id':f'{path.stem}-{index+1}','hash':hashlib.sha256(chunk.encode('utf-8')).hexdigest(),'text':chunk})
    return rows

def _load_cache():
    if CACHE.exists():
        try: return json.loads(CACHE.read_text(encoding='utf-8'))
        except (json.JSONDecodeError,OSError): pass
    return {}

def _save_cache(rows, vectorizer, matrix):
    CACHE.parent.mkdir(parents=True,exist_ok=True)
    data={'version':2,'method':'sklearn_tfidf_cosine','vocabulary':vectorizer.vocabulary_,'idf':vectorizer.idf_.tolist(),'chunks':{}}
    for i,row in enumerate(rows):
        data['chunks'][row['hash']]={'source':row['source'],'chunk_id':row['chunk_id'],'text':row['text'],'indices':matrix[i].indices.tolist(),'values':matrix[i].data.tolist()}
    CACHE.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')

def _get_index():
    rows=_load_chunks(); cached=_load_cache()
    if not rows: return [],None,None,0
    cached_chunks=cached.get('chunks',{})
    hashes={r['hash'] for r in rows}
    # Full cache hit: restore vocabulary, IDF weights and sparse document vectors without refitting.
    if cached.get('version')==2 and hashes.issubset(cached_chunks) and cached.get('vocabulary') and cached.get('idf'):
        vectorizer=_restore_vectorizer(cached['vocabulary'], cached['idf'])
        width=len(cached['vocabulary'])
        data=[]; indices=[]; indptr=[0]
        for row in rows:
            item=cached_chunks[row['hash']]
            indices.extend(item['indices']); data.extend(item['values']); indptr.append(len(data))
        matrix=csr_matrix((np.asarray(data),np.asarray(indices,dtype=np.int32),np.asarray(indptr,dtype=np.int32)),shape=(len(rows),width))
        return rows,vectorizer,matrix,len(rows)
    # Cold start or changed documents: fit once and persist vectors keyed by content hash.
    vectorizer,matrix=_fit_vectorizer([r['text'] for r in rows])
    _save_cache(rows,vectorizer,matrix)
    return rows,vectorizer,matrix,sum(r['hash'] in cached_chunks for r in rows)

def search_policy_docs(query:str,top_k:int=3)->dict:
    query=(query or '').strip()
    if not query: return {'success':False,'message':'Search query is empty.','results':[]}
    rows,vectorizer,matrix,hits=_get_index()
    if not rows: return {'success':False,'message':'No policy documents are available.','results':[]}
    qv=vectorizer.transform([query])
    if qv.nnz==0: return {'success':True,'query':query,'results':[],'cache_hits':hits,'message':'No matching policy terms were found.'}
    scores=_cosine_sim(qv,matrix)
    order=np.argsort(scores)[::-1][:max(1,min(int(top_k),10))]
    results=[]
    for idx in order:
        score=float(scores[idx])
        if score>0:
            row=rows[int(idx)]
            results.append({'source':row['source'],'chunk_id':row['chunk_id'],'score':round(score,4),'text':row['text']})
    return {'success':True,'query':query,'results':results,'cache_hits':hits,'message':'Retrieved policy context.' if results else 'No matching policy content was found.'}

def cache_status()->dict:
    rows=_load_chunks(); data=_load_cache(); hashes=set(data.get('chunks',{}))
    return {'document_chunks':len(rows),'cached_chunks':sum(r['hash'] in hashes for r in rows),'cache_file':str(CACHE.relative_to(ROOT)),'cache_version':data.get('version',0)}
