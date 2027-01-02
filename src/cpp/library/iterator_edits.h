// Records which iterators of a positional container an edit invalidated.
#pragma once

namespace std
{
/* An iterator keeps the count of edits at its creation. Of the edits since
 * then, only the last keeps its range, so a miss is possible but every
 * iterator reported invalid does refer to an erased element. */
struct __iterator_edits
{
  int count;
  int tracked_from; // iterators made before this count are not checked
  int all_erased;   // count after the last edit that invalidated every iterator
  int first;        // the last edit erased positions [first, last)
  int last;

  __iterator_edits()
    : count(0), tracked_from(0), all_erased(0), first(0), last(0)
  {
  }

  void erase(int from, int to)
  {
    ++count;
    first = from;
    last = to;
  }

  void insert()
  {
    erase(0, 0);
  }

  void erase_all()
  {
    insert();
    all_erased = count;
  }

  // swap() leaves the iterators valid, but in the other container.
  void swapped()
  {
    insert();
    tracked_from = count;
  }

  // The new count of an iterator that moves. After an edit its position no
  // longer tells which element it reaches, so it stops being checked.
  int moved(int made) const
  {
    return made == count || made < all_erased ? made : -1;
  }

  bool valid(int made, int pos) const
  {
    return made < tracked_from ||
           (made >= all_erased &&
            !(made + 1 == count && first <= pos && pos < last));
  }
};
} // namespace std
