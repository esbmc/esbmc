/* GitHub #9000 item 5: the body returns &h, not the &g the ensures states. */
static int g, h;

int *get()
{
  __ESBMC_ensures(__ESBMC_return_value == &g);
  return &h;
}
