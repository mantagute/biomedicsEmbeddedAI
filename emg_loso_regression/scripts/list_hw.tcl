# Lista dispositivos JTAG visíveis ao Vivado.
#   vivado -mode batch -source scripts/list_hw.tcl
open_hw_manager
connect_hw_server
puts "TARGETS: [get_hw_targets]"
open_hw_target
foreach d [get_hw_devices] {
    puts "DEVICE: $d  PART: [get_property PART $d]"
}
close_hw_manager
exit
