// check() aborts only when verbose is set, so the program runs forever.
extern void abort(void);
int verbose;

void check(int cond)
{
  if (!cond)
  {
    if (verbose)
      abort();
  }
}

int main(void)
{
  unsigned x = 0;
  while (1)
  {
    check(x % 2);
    x++;
  }
}
