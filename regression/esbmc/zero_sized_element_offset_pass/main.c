/* The elements have no size, so no offset is a multiple of it. */
struct empty
{
};
int nondet_int();
int main()
{
  struct empty a[4];
  char *p = (char *)a;
  char *q = nondet_int() ? p : p + 1;
  __ESBMC_assert(q - p <= 1, "one of the two offsets");
  return 0;
}
