"""
Test GCP Search Engine - External IP Testing
Tests quality and performance

"""

import json
import requests
from time import time

# ============================================================================
# CONFIGURATION
# ============================================================================

# Our GCP external IP
EXTERNAL_IP = "35.202.121.235"
BASE_URL = f"http://{EXTERNAL_IP}:8080"

# Load training queries
with open('queries_train.json', 'rt') as f:
    queries = json.load(f)

# ============================================================================
# EVALUATION METRICS 
# ============================================================================

def precision_at_k(true_list, predicted_list, k):
    """Calculate precision@k"""
    true_set = frozenset(true_list)
    predicted_list = predicted_list[:k]
    if len(predicted_list) == 0:
        return 0.0
    return round(len([1 for doc_id in predicted_list if doc_id in true_set]) / len(predicted_list), 3)

def recall_at_k(true_list, predicted_list, k):
    """Calculate recall@k"""
    true_set = frozenset(true_list)
    predicted_list = predicted_list[:k]
    if len(true_set) < 1:
        return 1.0
    return round(len([1 for doc_id in predicted_list if doc_id in true_set]) / len(true_set), 3)

def f1_at_k(true_list, predicted_list, k):
    """Calculate F1@k"""
    p = precision_at_k(true_list, predicted_list, k)
    r = recall_at_k(true_list, predicted_list, k)
    if p == 0.0 or r == 0.0:
        return 0.0
    return round(2.0 / (1.0/p + 1.0/r), 3)

def results_quality(true_list, predicted_list):
    """Calculate quality score (mean of P@5 and F1@30)"""
    p5 = precision_at_k(true_list, predicted_list, 5)
    f1_30 = f1_at_k(true_list, predicted_list, 30)
    if p5 == 0.0 or f1_30 == 0.0:
        return 0.0
    return round(2.0 / (1.0/p5 + 1.0/f1_30), 3)

# ============================================================================
# MAIN TEST
# ============================================================================

def main():
    print("=" * 70)
    print("GCP SEARCH ENGINE TEST")
    print("=" * 70)
    print(f"Testing: {BASE_URL}")
    print(f"Total queries: {len(queries)}")
    print()
    
    # Test results storage
    qs_res = []
    failed_queries = []
    
    print("Running tests...")
    print("-" * 70)
    
    for i, (query, true_wids) in enumerate(queries.items(), 1):
        duration, rq = None, None
        t_start = time()
        
        try:
            # Make request to search endpoint
            res = requests.get(f"{BASE_URL}/search", {'query': query}, timeout=35)
            duration = time() - t_start
            
            if res.status_code == 200:
                results = res.json()
                
                # Extract doc_ids 
                pred_wids = [str(doc_id) for doc_id, _ in results]
                
                # Calculate quality
                rq = results_quality(true_wids, pred_wids)
                
                if rq == 0.0:
                    failed_queries.append(query)
                
                # Print progress
                status = "V" if rq > 0 else "X"
                print(f"{status} {i:2d}. {query[:50]:50s} | Quality: {rq:.3f} | Time: {duration:.2f}s")
            else:
                print(f"X {i:2d}. {query[:50]:50s} | HTTP {res.status_code}")
                failed_queries.append(query)
                
        except requests.exceptions.Timeout:
            print(f"X {i:2d}. {query[:50]:50s} | TIMEOUT (>35s)")
            failed_queries.append(query)
        except Exception as e:
            print(f"X {i:2d}. {query[:50]:50s} | ERROR: {str(e)[:30]}")
            failed_queries.append(query)
        
        qs_res.append((query, duration, rq))
    
    print("-" * 70)
    print()
    
    # ========================================================================
    # RESULTS ANALYSIS
    # ========================================================================
    
    print("=" * 70)
    print("DETAILED RESULTS ANALYSIS")
    print("=" * 70)
    
    # Calculate statistics
    valid_results = [(q, d, r) for q, d, r in qs_res if r is not None and d is not None]
    quality_scores = [r for _, _, r in valid_results if r is not None]
    durations = [d for _, d, _ in valid_results if d is not None]
    
    if quality_scores:
        avg_quality = sum(quality_scores) / len(quality_scores)
        max_quality = max(quality_scores)
        min_quality = min(quality_scores)
        zero_quality_count = sum(1 for q in quality_scores if q == 0.0)
        
        print()
        print("Quality Metrics:")
        print(f"    Average Quality: {avg_quality:.3f}")
        print(f"    Max Quality: {max_quality:.3f}")
        print(f"    Min Quality: {min_quality:.3f}")
        print(f"    Queries with 0.0 quality: {zero_quality_count}/{len(quality_scores)}")
        print()
        
        # Quality assessment
        if avg_quality >= 0.1:
            print(f" V V V PASSING - Quality {avg_quality:.3f} exceeds minimum 0.1")
        else:
            print(f" X X X FAILING - Quality {avg_quality:.3f} below minimum 0.1")
        print()
    
    if durations:
        avg_duration = sum(durations) / len(durations)
        max_duration = max(durations)
        min_duration = min(durations)
        
        print("⏱️  Performance Metrics:")
        print(f"  Average Duration: {avg_duration:.2f}s")
        print(f"  Max Duration: {max_duration:.2f}s")
        print(f"  Min Duration: {min_duration:.2f}s")
        print()
        
        # Speed assessment
        if max_duration < 35:
            print(f" V V V PASSING - Max time {max_duration:.2f}s under 35s limit")
        else:
            print(f" X X X FAILING - Max time {max_duration:.2f}s exceeds 35s limit")
        
        # Efficiency points estimate
        if avg_duration < 2.0:
            efficiency_pts = "5-7/7"
        elif avg_duration < 3.0:
            efficiency_pts = "3-4/7"
        elif avg_duration < 4.0:
            efficiency_pts = "1-2/7"
        else:
            efficiency_pts = "0-1/7"
        
        print(f"  Estimated Efficiency Points: {efficiency_pts}")
        print()
    
    # Show best and worst queries
    print("...Top 5 Best :) Performing Queries:")
    best_queries = sorted(valid_results, key=lambda x: x[2], reverse=True)[:5]
    for i, (q, d, r) in enumerate(best_queries, 1):
        print(f"  {i}. '{q}' - Quality: {r:.3f}, Time: {d:.2f}s")
    
    print()
    print("...Top 5 Worst :( Performing Queries (non-zero):")
    non_zero_results = [(q, d, r) for q, d, r in valid_results if r > 0.0]
    if non_zero_results:
        worst_queries = sorted(non_zero_results, key=lambda x: x[2])[:5]
        for i, (q, d, r) in enumerate(worst_queries, 1):
            print(f"  {i}. '{q}' - Quality: {r:.3f}, Time: {d:.2f}s")
    else:
        print("  (All queries have zero quality)")
    
    if failed_queries:
        print()
        print(f" Failed Queries ({len(failed_queries)}):")
        for q in failed_queries[:10]:
            print(f"  - {q}")
    
    print()
    print("=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)
    
    # Final summary
    print()
    print("...SUMMARY:")
    print(f"  V Completed: {len(valid_results)}/{len(queries)} queries")
    print(f"  X Failed: {len(failed_queries)} queries")
    if quality_scores:
        print(f" - Average Quality: {avg_quality:.3f}")
        print(f" - Average Speed: {avg_duration:.2f}s")
    print()


if __name__ == "__main__":
    main()
