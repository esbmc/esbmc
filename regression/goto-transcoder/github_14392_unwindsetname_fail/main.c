unsigned nondet_uint(void);

#define BAIL()                                                                 \
  do                                                                           \
  {                                                                            \
    return -1;                                                                 \
  } while (0)

int f(unsigned char *a, unsigned n)
{
  if (n > 4)
    BAIL();

  for (unsigned i = 0; i <= n; i++)
    a[i] = 1;
  return 0;
}

int main(void)
{
  unsigned char a[4];
  f(a, nondet_uint());
  return 0;
}
