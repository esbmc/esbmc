// #8090: a reference bound to a call's result that points into one of the
// call's argument temporaries dangles once the full-expression ends.
//
// [class.temporary]/4: the temporaries created for the arguments are destroyed
// at the end of the full-expression, and [class.temporary]/6 does NOT extend
// their lifetime here because the reference binds to the function's *return*
// value, not directly to a temporary. clang++ -fsanitize=address aborts on this
// program. This is the shape std::min/std::max/std::minmax produce, so it is a
// common real-world dangling-reference bug.
//
// A temporary bound *directly* to a reference does have its lifetime extended
// ([class.temporary]/6): see temporary_lifetime_extension and
// dangling_temporary_ref_extended, which must keep verifying.
#include <cassert>

static const int &pick(const int &a, const int &b)
{
  return a < b ? a : b;
}

int main()
{
  const int &r = pick(4, 2);
  assert(r == 2);
  return 0;
}
