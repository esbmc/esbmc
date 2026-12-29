/* R54 residual: a record in a block has no enclosing FunctionDecl, so
 * get_decl_name gives it no function suffix. Blocks are unsupported today;
 * once they convert, this must report VERIFICATION FAILED (g's S differs). */
#include <assert.h>
#include <string.h>
int f(void) { return (^{ struct S { int a; int b; } s; memset(&s, 0, sizeof s); *(int *)&s = 7; return s.a; })(); }
int g(void) { return (^{ struct S { int b; int a; } s; memset(&s, 0, sizeof s); *(int *)&s = 7; return s.a; })(); }
int main(void) {
  assert(f() == 7);
  assert(g() == 7);
  return 0;
}
