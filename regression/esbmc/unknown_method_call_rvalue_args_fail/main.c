// A pointer variable passed next to `&x`, an array and `p + 1`, here through
// a conditional, is still invalidated by --unknown-method-args-check.
void unknown_method(int *a);
_Bool nondet_bool(void);
int a[2], b;

int main()
{
  int x = 1;
  int *p = a, *q = &b;
  unknown_method(&x);
  unknown_method(a);
  unknown_method(p + 1);
  unknown_method(nondet_bool() ? p : q);
  *p = 3;
  return 0;
}
