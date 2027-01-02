extern void abort(void);

void check(int cond)
{
  if (!cond)
    abort();
}

int main(void)
{
  unsigned n;
  for (unsigned i = 0; i < n; i++)
    check(i != 7);
  return 0;
}
