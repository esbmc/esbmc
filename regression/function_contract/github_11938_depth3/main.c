struct leaf
{
  int x;
};
struct mid
{
  int y;
  struct leaf *lp;
};
struct top
{
  int z;
  struct mid *mp;
  struct leaf *lp;
};

// t->lp and t->mp->lp point at the same leaf, which the clause lets f
// write through t->lp.
void f(struct top *t)
{
  __ESBMC_assigns(t->mp->y, t->lp->x);
  t->mp->y = 1;
  t->lp->x = 2;
}

int main(void)
{
  struct leaf a = {0};
  struct mid m = {0, &a};
  struct top t = {0, &m, &a};
  f(&t);
  return 0;
}
