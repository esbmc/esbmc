/* GitHub #9000 item 5: in C++, __ESBMC_return_value has the function's return
 * type, so an ensures can compare a returned pointer with one. */
static int g;

int *get()
{
  __ESBMC_ensures(__ESBMC_return_value == &g);
  return &g;
}
