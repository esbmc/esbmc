// `&x`, an array and `p + 1` are held in no variable, so a call passing them
// invalidates nothing; --unknown-method-args-check aborted on them.
void unknown_method(int *a);
_Bool nondet_bool(void);
int a[2];

int main()
{
  int x = 1;
  int *p = a;
  unknown_method(&x);
  unknown_method(a);
  unknown_method(p + 1);
  unknown_method(nondet_bool() ? &x : p);
  x = 2;
  *p = 3;
  return 0;
}
