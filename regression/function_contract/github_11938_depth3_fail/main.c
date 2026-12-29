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

void f(struct top *t)
{
  __ESBMC_assigns(t->mp->y);
  t->mp->y = 1;
  t->mp->lp->x = 2;
}

int main(void)
{
  struct leaf a = {0}, b = {0};
  struct mid m = {0, &a};
  struct top t = {0, &m, &b};
  f(&t);
  return 0;
}
