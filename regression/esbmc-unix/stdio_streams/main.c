#include <assert.h>
#include <stdio.h>
int main(void)
{
  int c = ungetc('a', stdin);
  assert(c == 'a' || c == EOF);
  assert(ungetc(EOF, stdin) == EOF);
  c = putc('b', stdout);
  assert(c == 'b' || c == EOF);
  assert(setvbuf(stdout, NULL, 77, 0) != 0);

  fpos_t p;
  if (fgetpos(stdin, &p) == 0)
    c = fsetpos(stdin, &p);

  FILE *f = tmpfile();
  if (!f)
    return 0;
  assert(f != stdin && f != stdout);
  FILE *g = freopen("a", "r", f);
  if (g)
  {
    assert(g == f);
    c = fgetc(g);
    fclose(g);
  }
}
