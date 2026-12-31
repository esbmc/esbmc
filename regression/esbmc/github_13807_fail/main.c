struct entry { int off; };
static const struct entry table[];
int main(void) { return table[2].off; }
static const struct entry table[] = {{3}, {7}};
