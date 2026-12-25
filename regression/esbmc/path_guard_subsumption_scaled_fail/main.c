/* Caller and callee both derive a row, a column and a byte offset from one
 * index. The caller allows column 6, which the callee refuses. */
unsigned int nondet_uint(void);

static int read_cell(unsigned int i, unsigned int width)
{
  unsigned int row = i / width;
  unsigned int column = i % width;
  unsigned int offset = i * 4;
  if (row > 3)
    return -1;
  if (column > 5)
    return -2;
  if (offset > 90)
    return -3;
  return 0;
}

int main(void)
{
  unsigned int i = nondet_uint(), width = nondet_uint();
  if (width == 0)
    return 0;
  unsigned int row = i / width, column = i % width, offset = i * 4;
  if (row > 3)
    return 0;
  if (column > 6)
    return 0;
  if (offset > 90)
    return 0;
  __ESBMC_assert(read_cell(i, width) == 0, "the caller checked the cell");
  return 0;
}
