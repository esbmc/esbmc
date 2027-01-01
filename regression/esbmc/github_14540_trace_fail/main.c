// The model has no value for an array of structs, and the trace reads a byte
// of it.
struct entry
{
  unsigned char key;
  unsigned char value;
};
struct table
{
  struct entry entries[2];
  unsigned char count;
};
struct table nondet_table(void);
unsigned nondet_uint(void);

int main()
{
  struct table t = nondet_table();
  unsigned i = nondet_uint();
  __ESBMC_assume(i < sizeof(t.entries));
  unsigned char byte = ((unsigned char *)&t)[i];
  __ESBMC_assert(byte != 3, "no byte is 3");
}
