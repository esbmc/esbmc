/* R54 residual: a record in a captured region (CapturedDecl, as OpenMP
 * builds) has no enclosing FunctionDecl, so get_decl_name gives it no
 * function suffix. Captured statements are unsupported today; once they
 * convert, this must report VERIFICATION FAILED (g's S differs). */
#include <assert.h>
#include <string.h>
int f(void)
{
  int r = 0;
#pragma clang __debug captured
  { struct S { int a; int b; } s; memset(&s, 0, sizeof s); *(int *)&s = 7; r = s.a; }
  return r;
}
int g(void)
{
  int r = 0;
#pragma clang __debug captured
  { struct S { int b; int a; } s; memset(&s, 0, sizeof s); *(int *)&s = 7; r = s.a; }
  return r;
}
int main(void)
{
  assert(f() == 7);
  assert(g() == 7);
  return 0;
}
