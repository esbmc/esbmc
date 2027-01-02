/* The names in <err.h> are not reserved: these are not its functions. */
extern void err(const char *message);
extern int warn(int code);

int main(void)
{
  err("this one returns");
  __ESBMC_assert(warn(3) == 3, "any value");
  return 0;
}
