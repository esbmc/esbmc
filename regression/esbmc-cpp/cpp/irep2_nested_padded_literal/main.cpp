// A literal whose member is a padded struct, followed by a pointer member:
// the outer literal must take the tag's padded layout.
struct M
{
  int v;
};
struct R
{
  M *m;
  int k;
};
struct O
{
  R r;
  M *n;
};
int main()
{
  M a{1}, b{2};
  O o{{&a, 7}, &b};
  __ESBMC_assert(o.r.k == 7, "k");
  __ESBMC_assert(o.r.m->v == 1, "r.m");
  __ESBMC_assert(o.n->v == 2, "n");
  return 0;
}
