/* GitHub #13310, #13349: c <= 1 is not inductive and must be dropped, not
 * proved because the check stops at the havoc. */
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
  struct it *q = __VERIFIER_nondet_pointer();
  int c = 0;
  while (i.pos < 3)
  {
    q = &i;
    next(q);
    c++;
  }
  __ESBMC_assert(c <= 1, "end");
}
