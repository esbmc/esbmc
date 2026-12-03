// Issue #11143: report.json entries carry the id of the witness they describe.
int nondet_int(void);

int main(void)
{
  int a[4];
  int i = nondet_int();
  a[i] = 0;
  return 0;
}
