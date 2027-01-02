const int NUM_FLOORS = 4;

struct elevator_t
{
  bool car_open;
  bool hall_open[NUM_FLOORS];
};

void do_open_hall(elevator_t &elev)
{
  elev.hall_open[0] = true;
}

int main()
{
  elevator_t elev;
  elev.car_open = true;
  __ESBMC_loop_invariant(elev.car_open);
  while (true)
    do_open_hall(elev);
}
