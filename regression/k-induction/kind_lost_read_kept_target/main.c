unsigned nondet_uint(void);
char a[6];

// The havoc gives p its object back, so the step still proves the read.
int main(void)
{
  char *p = a;
  unsigned n = nondet_uint();
  for (unsigned i = 0; i < n; i++)
  {
    char c = *p;
    p = a + i % 6;
  }
  return 0;
}
