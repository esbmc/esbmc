/* The three bytes after x are not inputs: two witnesses, not one for each
   value they can hold. */
struct s
{
  char x;
  int y;
};
int main(void)
{
  struct s a[2];
  __ESBMC_assume(a[0].x == 1 && a[0].y == 0 && a[1].x == 0);
  __ESBMC_assert(a[1].y < 5 || a[1].y > 6, "member");
  return 0;
}
