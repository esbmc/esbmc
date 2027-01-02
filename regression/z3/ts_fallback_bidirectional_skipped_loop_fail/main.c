// The loop may be skipped, so i can be 0 after it; the assertion is violated.
extern unsigned char __VERIFIER_nondet_uchar(void);
int main()
{
  int a[2] = {0, 0};
  int *p = a;
  unsigned char i = 0;
  if (__VERIFIER_nondet_uchar() < 128)
    for (;;)
    {
      p = (p == a) ? a + 1 : a;
      if (i >= 10)
        break;
      i = i + 1;
    }
  __ESBMC_assert(i != 0, "loop entered");
  return 0;
}
