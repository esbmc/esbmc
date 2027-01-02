void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}

static void one(int a)
{
  reach_error();
}
static void two(int a, int b)
{
}

int main(void)
{
  void (*p)(int, int) = two;
  p = (void (*)(int, int))one;
  // Undefined, but symex calls one, so this is no proof.
  p(1, 2);
  return 0;
}
