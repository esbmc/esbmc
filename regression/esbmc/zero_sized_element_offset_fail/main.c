/* The array has no byte to read at either offset. */
struct empty
{
};
int nondet_int();
int main()
{
  struct empty a[4];
  char *p = (char *)a;
  char *q = nondet_int() ? p : p + 1;
  char c = *q;
  return 0;
}
