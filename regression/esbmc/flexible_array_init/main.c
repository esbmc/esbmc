#include <assert.h>

struct table
{
  int n;
  char kind;
  short d[];
};

/* GNU C: the initializer gives the object room for the elements. */
static struct table g = {3, 'a', {1, 2, 3}};
static struct table *const all[] = {&g, 0};

struct text
{
  int n;
  char s[];
} word = {.s = "abc", .n = 4};

static int sum(const struct table *t)
{
  int s = 0;
  for (int i = 0; i < t->n; i++)
    s += t->d[i];
  return s;
}

int main(void)
{
  static struct table local = {1, 'b', {7}};
  assert(g.d[2] == 3 && g.kind == 'a');
  assert(sum(&g) == 6 && sum(all[0]) == 6 && sum(&local) == 7);
  assert(word.s[2] == 'c' && word.s[3] == 0 && word.n == 4);
  g.d[1] = 5;
  assert(all[0]->d[1] == 5);
  /* C17 6.7.2.1p18: neither sizeof nor a copy has the elements. */
  struct table copy = g;
  assert(copy.n == 3 && copy.kind == 'a');
  assert(sizeof g == sizeof(struct table));
  return 0;
}
