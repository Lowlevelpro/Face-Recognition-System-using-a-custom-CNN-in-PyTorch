//implementing RISC-V 5-stage pipeline in verilog
//source: Computer Organisation and Design by David A. Patterson and John L. Hennessy


module program_counter(clk,rst,pc_in,pc_out);
    input clk,rst;
    input [31:0] pc_in;
    output [31:0] pc_out;

    reg [31:0] pc_out;

    always @(posedge clk or posedge rst) begin
        if(rst) begin
            pc_out<=32'b00;
        end else begin
            pc_out<=pc_in;
        end
    end
endmodule

module nextPC(frompc,nextpc);  // pcplus4
    input [31:0] frompc;
    output [31:0] nextpc;

    assign nextpc = 4+frompc;
endmodule

module InstructionMem(clk,rst,read_address,instruction_out); //instruction memory
    input clk,rst;
    input [31:0] read_address;
    output reg [31:0] instruction_out;

    reg [31:0] I_set [63:0];
    integer k;
    always @(posedge clk or posedge rst) begin
        if(rst) begin
            for(k=0;k<64;k=k+1) begin
                I_set[k]<=32'b00;
            end
        end else begin
            instruction_out<=I_set[read_address];
        end
    end
endmodule

module reg_file(clk,rst,regwrite,rs1,rs2,rd,write_data,read_data1,read_data2); //register files which store the register's value
    input clk,rst,regwrite;
    input [4:0] rs1,rs2,rd;
    output [31:0] read_data1,read_data2;
    input [31:0] write_data;

    reg [31:0] registers[31:0];
    integer k;

    always @(posedge clk or posedge rst) begin
        if(rst) begin
            for(k=0;k<32;k=k+1) begin
                registers[k]<=32'b00;
            end
        end else if(regwrite) begin
            registers[rd]<=write_data;
        end
    end

    assign read_data1 = registers[rs1];
    assign read_data2 = registers[rs2];
endmodule

module immGen(opcode,instruction,Immext); //immediate generator
    input [6:0] opcode;
    input [31:0] instruction;
    output reg [31:0] Immext;

    always @(*) begin
        case(opcode) 
            7'b0000011 : Immext = {{20{instruction[31]}},instruction[31:20]};
            7'b0100011 : Immext = {{20{instruction[31]}},instruction[31:25],instruction[11:7]};
            7'b1100011 : Immext = {{19{instruction[31]}},instruction[31],instruction[7],instruction[30:25],instruction[11:8],1'b0};
        endcase
    end
endmodule

module control_unit(instruction,branch,memRead,memtoReg,ALUop,memWrite,ALUsrc,Regwrite); //main control unit
    input [6:0] instruction;
    output reg branch,memRead,memtoReg,memWrite,ALUsrc,Regwrite;
    output reg [1:0] ALUop;

    always @(*) begin  
        case (instruction)
            7'b0110011 : {ALUsrc,memtoReg,Regwrite,memRead,memWrite,branch,ALUop} = 8'b001000_01;
            7'b0000011 : {ALUsrc,memtoReg,Regwrite,memRead,memWrite,branch,ALUop} = 8'b111100_00;
            7'b0100011 : {ALUsrc,memtoReg,Regwrite,memRead,memWrite,branch,ALUop} = 8'b100010_00;
            7'b1100011 : {ALUsrc,memtoReg,Regwrite,memRead,memWrite,branch,ALUop} = 8'b000001_01;
        endcase
    end
endmodule

module ALU_unit(A,B,control_in,ALU_res,zero);
    input [31:0] A,B;
    input [3:0] control_in;
    output reg zero;
    output reg[31:0] ALU_res;

    always @(*) begin
        case (control_in) 
            4'b0000 : begin zero = 0;
                            ALU_res = A & B; end
            4'b0001 : begin zero = 0;
                            ALU_res = A | B; end
            4'b0010 : begin zero = 0;
                            ALU_res = A + B; end
            4'b0110 : begin if(A==B) zero = 1; else zero = 0; ALU_res = A - B; end
        endcase
    end
endmodule

module ALU_ctrl(ALUop,func3,func7,contrlOut); //ALU control
    input [1:0] ALUop;
    input [2:0] func3;
    input func7;
    output reg [3:0] contrlOut;

    always @(*) begin
        case({ALUop, func7,func3})
            6'b00_0_000 : contrlOut = 4'b0010;
            6'b01_0_000 : contrlOut = 4'b0110;
            6'b10_0_000 : contrlOut = 4'b0010;
            6'b10_1_000 : contrlOut = 4'b0110;
            6'b10_0_111 : contrlOut = 4'b0000;
            6'b10_0_110 : contrlOut = 4'b0001;
        endcase
    end
endmodule

module DataMem(clk,rst,memWrite,memRead,read_address,write_data,Memdata_out); //Data memory
    input clk,rst,memWrite,memRead;
    input [31:0] read_address,write_data;
    output [31:0] Memdata_out;

    reg [31:0] D_mem[63:0];
    integer k;
    always @(posedge clk or posedge rst) begin
        if(rst) begin
            for(k=0;k<64;k=k+1) begin
                D_mem[k] <= 32'b00;
            end
        end
        else if(memWrite) begin
            D_mem[read_address] <= write_data;
        end 
    end
    assign Memdata_out = (memRead) ? D_mem[read_address] : 32'b00;

endmodule

module adderPC(in1,in2,sumout);
    input [31:0] in1,in2;
    output [31:0] sumout;

    assign sumout = in1+in2;
endmodule

module and_logic(branch,zero,and_out);
    input branch,zero;
    output and_out;

    assign and_out=branch & zero;
endmodule

module mux(src,A,B,Muxout);
    input src;
    input [31:0] A,B;
    output [31:0] Muxout;

    assign Muxout=(!src)?A:B;
endmodule


module top(clk,rst);
    input clk,rst;
    wire [31:0] pc_,instruction_,readData1_,readData2_,immediate_,mux1_,sum_Pc,nextPc_,nextPc_4,alu_res,memData_,writeRes_;
    wire regWrite_,alusrc_,zero_,branch_,sel1_,mem2reg_,memread_,memwrite_;
    wire [1:0] alu_op;
    wire [3:0] alucontrol_;

    program_counter pc(.clk(clk),.rst(rst),.pc_in(nextPc_),.pc_out(pc_));
    nextPC nex_pc(.frompc(pc_),.nextpc(nextPc_4));
    InstructionMem instruction_mem(.clk(clk),.rst(rst),.read_address(pc_),.instruction_out(instruction_));
    reg_file reg_File(.clk(clk),.rst(rst),.regwrite(regWrite_),.rs1(instruction_[19:15]),.rs2(instruction_[24:20]),.rd(instruction_[11:7]),.write_data(writeRes_),.read_data1(readData1_),.read_data2(readData2_));
    immGen Immdiate_gen(.opcode(instruction_[6:0]),.instruction(instruction_),.Immext(immediate_));
    control_unit ControlUnit(.instruction(instruction_[6:0]),.branch(branch_),.memRead(memread_),.memtoReg(mem2reg_),.ALUop(alu_op),.memWrite(memwrite_),.ALUsrc(alusrc_),.Regwrite(regWrite_));
    ALU_ctrl aluControl_(.ALUop(alu_op),.func3(instruction_[14:12]),.func7(instruction_[30]),.contrlOut(alucontrol_));
    ALU_unit aluUnit_(.A(readData1_),.B(mux1_),.control_in(alucontrol_),.ALU_res(alu_res),.zero(zero_));
    mux alumux_(.src(alusrc_),.A(readData2_),.B(immediate_),.Muxout(mux1_));
    adderPC adderPc_(.in1(pc_),.in2(immediate_),.sumout(sum_Pc));
    and_logic And_(.branch(branch_),.zero(zero_),.and_out(sel1_));
    mux nextPC_(.src(sel1_),.A(nextPc_4),.B(sum_Pc),.Muxout(nextPc_));
    DataMem Datamemory_(.clk(clk),.rst(rst),.memWrite(memwrite_),.memRead(memread_),.read_address(alu_res),.write_data(readData2_),.Memdata_out(memData_));
    mux outRes_(.src(mem2reg_),.A(alu_res),.B(memData_),.Muxout(writeRes_));

endmodule