// x - 5u > 0u only excludes x == 5, so x may be 0 and y never changes.
extern unsigned __VERIFIER_nondet_uint(void);

int main(void)
{
  unsigned x = __VERIFIER_nondet_uint();
  int y = 10;
  if (x - 5u > 0u)
    while (y > 0)
      if (x > 5u)
        y--;
  return 0;
}
