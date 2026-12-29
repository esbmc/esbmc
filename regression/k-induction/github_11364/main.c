/* #11364: fill's exit path sits before its latch, but runs once, after the loop. */
_Bool nondet_bool(void);

void set(int *q)
{
  *q = 1;
}

void fill(int **pp)
{
  unsigned i = 0;
head:
  if (i == 10)
    goto out;
  goto latch;
out:
  set(*pp);
  return;
latch:
  i++;
  goto head;
}

void (*keep)(int **) = fill;

int main(void)
{
  unsigned x = 0;
  while (nondet_bool())
  {
    if (x < 10)
      x++;
    __ESBMC_assert(x <= 10, "x <= 10");
  }
  return 0;
}
