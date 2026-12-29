/* GitHub #13310, with a false assertion after the loop. */
struct it
{
  int pos;
};
void next(struct it *p)
{
  p->pos++;
}
int main()
{
  struct it i = {0};
  struct it *q;
  __ESBMC_loop_invariant(0 <= i.pos && i.pos <= 3);
  while (i.pos < 3)
  {
    q = &i;
    next(q);
  }
  __ESBMC_assert(i.pos == 2, "end");
}
