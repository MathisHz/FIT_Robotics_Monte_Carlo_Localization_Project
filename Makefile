all:
	@echo ""
	@echo "-----------------------------------------"
	@echo "VUT FIT - Robotics (ROBa) - 2026/2027"
	@echo "Monte Carlo Localization SoftwareProject"
	@echo "-----------------------------------------"
	@echo ""
	@echo "Use 'make gui (<number_of_particles>, default=400)' to run the graphical interface (keyboard input)."
	@echo "Use 'make eval' to run the evaluation (no gui)."
	@echo "Use 'make clean' to clean up the project (erase __pycache__)."
	@echo ""

gui:
	@python3 gui.py $(filter-out $@,$(MAKECMDGOALS))

eval:
	@python3 eval.py $(filter-out $@,$(MAKECMDGOALS))

clean:
	@rm -rf __pycache__

%:
	@: