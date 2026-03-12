"""
Kadane's Algorithm for Performance Streak Detection.

Core innovation: Uses inverted Kadane's algorithm to find the worst
contiguous performance streak. When the model consistently fails,
this detects the worst run of failures efficiently in O(n).

Scoring system:
  - Correct prediction → +1
  - Wrong prediction   → -1

The algorithm finds the contiguous subsequence with the minimum sum,
which represents the worst performance streak.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class StreakResult:
    """Result of a streak detection analysis."""
    worst_sum: int          # Sum of the worst streak (negative = bad)
    start_idx: int          # Start index of the worst streak
    end_idx: int            # End index of the worst streak (inclusive)
    streak_length: int      # Length of the worst streak
    scores: list[int]       # The original scores in the streak
    
    @property
    def severity(self) -> str:
        """Classify the severity of the worst streak."""
        if self.worst_sum >= 0:
            return "healthy"
        elif self.worst_sum > -3:
            return "minor"
        elif self.worst_sum > -5:
            return "warning"
        elif self.worst_sum > -10:
            return "critical"
        else:
            return "severe"
    
    @property
    def needs_retraining(self) -> bool:
        """Check if the streak warrants retraining."""
        return self.severity in ("critical", "severe")
    
    def __repr__(self) -> str:
        return (
            f"StreakResult(worst_sum={self.worst_sum}, "
            f"range=[{self.start_idx}:{self.end_idx}], "
            f"length={self.streak_length}, "
            f"severity='{self.severity}')"
        )


def find_worst_streak(scores: list[int]) -> StreakResult:
    """
    Find the worst contiguous performance streak using Kadane's algorithm.
    
    This uses the "inverted Kadane's" approach:
    1. Negate all scores (so -1 becomes +1 and +1 becomes -1)
    2. Apply standard Kadane's to find max subarray (= worst original streak)
    3. Return the result with original (negative) scoring
    
    Args:
        scores: List of +1 (correct) and -1 (wrong) prediction scores
    
    Returns:
        StreakResult with worst streak details
    
    Time Complexity: O(n)
    Space Complexity: O(1)
    
    Examples:
        >>> find_worst_streak([1, 1, -1, -1, -1, 1, 1])
        StreakResult(worst_sum=-3, range=[2:4], length=3, severity='warning')
        
        >>> find_worst_streak([1, 1, 1, 1])
        StreakResult(worst_sum=-1, range=[0:0], length=1, severity='healthy')
    """
    if not scores:
        return StreakResult(
            worst_sum=0, start_idx=0, end_idx=0,
            streak_length=0, scores=[]
        )
    
    if len(scores) == 1:
        return StreakResult(
            worst_sum=scores[0] if scores[0] < 0 else 0,
            start_idx=0, end_idx=0,
            streak_length=1,
            scores=scores[:],
        )
    
    # Negate scores: we want minimum subarray, Kadane's finds maximum
    negated = [-s for s in scores]
    
    # Standard Kadane's algorithm on negated scores
    max_sum = negated[0]
    current_sum = negated[0]
    start = 0
    end = 0
    temp_start = 0
    
    for i in range(1, len(negated)):
        if current_sum + negated[i] < negated[i]:
            # Start a new subarray
            current_sum = negated[i]
            temp_start = i
        else:
            # Extend current subarray
            current_sum += negated[i]
        
        if current_sum > max_sum:
            max_sum = current_sum
            start = temp_start
            end = i
    
    # Convert back: worst streak sum is the negation of max_sum
    worst_sum = -max_sum
    
    # If worst_sum is positive, all predictions were good
    # In that case, find the single worst score
    if worst_sum > 0:
        min_val = min(scores)
        min_idx = scores.index(min_val)
        return StreakResult(
            worst_sum=min_val,
            start_idx=min_idx,
            end_idx=min_idx,
            streak_length=1,
            scores=[min_val],
        )
    
    return StreakResult(
        worst_sum=worst_sum,
        start_idx=start,
        end_idx=end,
        streak_length=end - start + 1,
        scores=scores[start:end + 1],
    )


def find_all_bad_streaks(
    scores: list[int],
    threshold: int = -3,
) -> list[StreakResult]:
    """
    Find ALL contiguous streaks below a threshold.
    
    Unlike find_worst_streak which returns only the single worst,
    this scans for all contiguous negative runs.
    
    Args:
        scores: List of +1/-1 scores
        threshold: Minimum sum to qualify as a "bad streak"
    
    Returns:
        List of StreakResult objects, sorted by severity (worst first)
    """
    streaks = []
    n = len(scores)
    
    i = 0
    while i < n:
        # Find start of a negative run
        if scores[i] == -1:
            start = i
            current_sum = 0
            worst_in_run = 0
            worst_end = i
            
            # Extend through the run (allow some +1s within)
            while i < n:
                current_sum += scores[i]
                if current_sum < worst_in_run:
                    worst_in_run = current_sum
                    worst_end = i
                
                # Stop if we've recovered significantly
                if current_sum > 2:
                    break
                i += 1
            
            if worst_in_run <= threshold:
                streaks.append(StreakResult(
                    worst_sum=worst_in_run,
                    start_idx=start,
                    end_idx=worst_end,
                    streak_length=worst_end - start + 1,
                    scores=scores[start:worst_end + 1],
                ))
        else:
            i += 1
    
    # Sort by severity (most negative first)
    streaks.sort(key=lambda s: s.worst_sum)
    return streaks


def compute_adaptive_threshold(
    history_length: int,
    base_threshold: int = -5,
    min_threshold: int = -3,
    max_threshold: int = -15,
) -> int:
    """
    Compute an adaptive threshold based on history length.
    
    Longer histories tolerate slightly worse streaks before triggering,
    since the model has more context to learn from.
    
    Args:
        history_length: Number of predictions in history
        base_threshold: Default threshold for medium histories
        min_threshold: Threshold for very short histories
        max_threshold: Threshold for very long histories
    
    Returns:
        Adaptive threshold value (negative integer)
    """
    if history_length < 20:
        return min_threshold
    elif history_length < 100:
        return base_threshold
    elif history_length < 500:
        return base_threshold - 2
    else:
        return max(max_threshold, base_threshold - 5)


if __name__ == "__main__":
    # Demo: Kadane's algorithm in action
    print("=== Kadane's Algorithm Demo ===\n")
    
    test_cases = [
        ("All correct", [1, 1, 1, 1, 1]),
        ("All wrong", [-1, -1, -1, -1, -1]),
        ("Mixed (streak in middle)", [1, 1, -1, -1, -1, 1, 1]),
        ("Mixed (streak at end)", [1, 1, 1, -1, -1, -1, -1]),
        ("Alternating", [1, -1, 1, -1, 1, -1, 1]),
        ("Recovery after bad streak", [1, -1, -1, -1, -1, 1, 1, 1, 1, 1]),
        ("Two bad streaks", [-1, -1, 1, 1, -1, -1, -1, 1, -1, -1]),
    ]
    
    for name, scores in test_cases:
        result = find_worst_streak(scores)
        print(f"{name}:")
        print(f"  Scores:  {scores}")
        print(f"  Result:  {result}")
        print(f"  Needs retraining: {result.needs_retraining}")
        print()
